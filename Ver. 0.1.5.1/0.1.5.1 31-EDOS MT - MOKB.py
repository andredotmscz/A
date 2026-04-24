import sys
sys.stdout.reconfigure(encoding="utf-8")  # Ensures Unicode box chars work on Windows CMD/PowerShell

import json
import os
import threading
import time

import numpy as np
import sounddevice as sd
from pynput import keyboard

# See GUIDE.txt for tuning instructions (vibrato, tremolo, ADSR, frequency, delay).


# =============================================================================
# CONFIGURATION
# =============================================================================

class SynthConfig:
    """
    Central settings for the synthesizer.
    Edit values here to change the default behaviour on startup.
    See GUIDE.txt for what each value does.
    """

    def __init__(self):
        # ── Audio engine ──────────────────────────────────────────────────
        self.sample_rate      = 44100   # samples per second (standard: 44100)
        self.base_freq        = 440.0   # pitch of step 0 in Hz (A4 = 440.0)
        self.amplitude        = 0.18    # master volume: 0.0 silent, 1.0 max
        self.steps_per_octave = 31      # 31-EDO tuning — do not change
        self.block_size       = 512     # audio block size; lower = less latency

        # ── ADSR envelope ─────────────────────────────────────────────────
        # See GUIDE.txt for click-safe minimum values
        self.attack_time      = 0.02    # seconds to fade in on key press
        self.decay_time       = 0.15    # seconds to fall to sustain level
        self.sustain_level    = 0.70    # volume while key is held (0.0-1.0)
        self.release_time     = 0.25    # seconds to fade out after key release

        # ── Delay / echo effect ───────────────────────────────────────────
        self.delay_enabled    = False
        self.delay_time       = 0.22    # gap before echo (seconds)
        self.delay_feedback   = 0.35    # echo tail strength: keep below 0.7
        self.delay_mix        = 0.22    # 0.0 = dry only, 1.0 = echo only

        # ── Switches ──────────────────────────────────────────────────────
        self.adsr_enabled     = True    # False = organ-like instant on/off


# =============================================================================
# KEYMAP MANAGER
# =============================================================================

class KeymapManager:
    """
    Loads keyboard layouts from a JSON file.
    Each layout maps letter keys to microtonal step numbers.
    Press ENTER during play to cycle through layouts.
    """

    def __init__(self, json_path: str, default_name: str = "Asc"):
        with open(json_path, "r") as f:
            self.all_keymaps = json.load(f)

        if default_name not in self.all_keymaps:
            default_name = next(iter(self.all_keymaps))

        self.current_name = default_name

    @property
    def current_map(self) -> dict:
        """The active key -> step dictionary."""
        return self.all_keymaps[self.current_name]

    def next_keymap(self):
        """Rotate to the next keymap and announce it."""
        names = list(self.all_keymaps.keys())
        idx = names.index(self.current_name)
        self.current_name = names[(idx + 1) % len(names)]
        print(f"Switched to keymap: {self.current_name}")

    def get_step(self, key_char: str):
        """Return the step offset for a key, or None if unmapped."""
        return self.current_map.get(key_char)


# =============================================================================
# TIMBRE MANAGER
# =============================================================================

class TimbreManager:
    """
    Manages the colour of the sound by choosing how harmonics are mixed.
    Press apostrophe (\') to cycle through timbres while playing.
    """

    def __init__(self):
        self.timbres = ["sine", "warm", "bright", "hollow", "square"]
        self.index = 0

    @property
    def current(self) -> str:
        return self.timbres[self.index]

    def next(self):
        """Step to the next timbre."""
        self.index = (self.index + 1) % len(self.timbres)
        print(f"Timbre for new notes: {self.current}")

    def make_wave(self, phase_array: np.ndarray, timbre: str) -> np.ndarray:
        """
        Turn a phase accumulator into a waveform.

        phase_array holds cumulative oscillator phase in cycles.
        Multiplying by 2*pi converts to radians for np.sin.
        Different timbres are made by summing sine waves at whole-number
        multiples of the base frequency (harmonics), then scaling down
        so the total does not exceed +/-1.
        """
        base = 2 * np.pi * phase_array

        if timbre == "sine":
            # Pure single-frequency tone — no harmonics
            return np.sin(base)

        if timbre == "warm":
            # Quiet 2nd and 3rd harmonics for an analogue-like warmth
            return (
                1.00 * np.sin(base) +
                0.30 * np.sin(2 * base) +
                0.15 * np.sin(3 * base)
            ) * 0.7

        if timbre == "bright":
            # Strong upper harmonics — sharp, present sound
            return (
                1.00 * np.sin(base) +
                0.70 * np.sin(2 * base) +
                0.50 * np.sin(3 * base) +
                0.30 * np.sin(4 * base)
            ) * 0.45

        if timbre == "hollow":
            # Odd harmonics only (1st, 3rd, 5th) — flute or hollow pipe sound
            return (
                1.00 * np.sin(base) +
                0.50 * np.sin(3 * base) +
                0.25 * np.sin(5 * base)
            ) * 0.6

        if timbre == "square":
            # np.sign gives +1 or -1, approximating a square wave cheaply
            return np.sign(np.sin(base)) * 0.4

        return np.sin(base)  # safety fallback


# =============================================================================
# EVENT RECORDER
# =============================================================================

class EventRecorder:
    """
    Records note, timbre, and sustain events with timestamps so a
    performance can be played back exactly as it was recorded.
    TAB = start/stop recording, \\ = play once, ` = loop.
    """

    def __init__(self):
        self.recording   = False
        self.playing     = False
        self.looping     = False
        self.events      = []
        self.record_start = 0.0
        self.play_thread = None
        self.stop_event  = threading.Event()

    def toggle_record(self):
        """Start recording (and clear old events) or stop recording."""
        self.recording = not self.recording
        if self.recording:
            self.events = []
            self.record_start = time.time()
            print("Recording: ON")
        else:
            print(f"Recording: OFF ({len(self.events)} events)")

    def log(self, kind: str, payload: dict):
        """Append a timestamped event. No-op when not recording."""
        if not self.recording:
            return
        self.events.append({
            "time":    time.time() - self.record_start,
            "kind":    kind,
            "payload": payload,
        })

    def _play_events_once(self, synth):
        """
        Replay all events in real time.
        Busy-waits in 1 ms slices so we can respond to stop requests
        without over-sleeping and drifting out of rhythm.
        """
        start = time.time()
        for event in self.events:
            if self.stop_event.is_set():
                return
            wait = event["time"] - (time.time() - start)
            if wait > 0:
                end_wait = time.time() + wait
                while time.time() < end_wait:
                    if self.stop_event.is_set():
                        return
                    time.sleep(0.001)
            kind    = event["kind"]
            payload = event["payload"]
            if kind == "note_on":
                synth.note_on(
                    payload["source"], payload["freq"],
                    payload["timbre"], payload.get("velocity", 1.0),
                )
            elif kind == "note_off":
                synth.note_off(payload["source"])
            elif kind == "timbre":
                synth.set_timbre(payload["timbre"])
            elif kind == "sustain":
                # Restore the exact state, not just toggle blindly
                synth.set_sustain(payload["active"])

    def playback(self, synth):
        """Play the recording once in a background daemon thread."""
        if self.looping:
            print("Playback blocked: loop playback is active")
            return
        if not self.events:
            print("Playback: no recorded events")
            return
        if self.playing:
            return

        def runner():
            self.playing = True
            self.stop_event.clear()
            print("Playback: ON")
            self._play_events_once(synth)
            self.playing = False
            print("Playback: OFF")

        self.play_thread = threading.Thread(target=runner, daemon=True)
        self.play_thread.start()

    def toggle_loop(self, synth):
        """Toggle infinite loop playback of the current recording."""
        if not self.events:
            print("Loop: no recorded events")
            return
        if self.looping:
            self.looping = False
            self.stop_event.set()
            print("Loop playback: OFF")
            return
        if self.playing:
            print("Loop blocked: one-shot playback is active")
            return

        def runner():
            self.looping = True
            self.playing = True
            self.stop_event.clear()
            print("Loop playback: ON")
            while not self.stop_event.is_set():
                self._play_events_once(synth)
            self.looping = False
            self.playing = False

        self.play_thread = threading.Thread(target=runner, daemon=True)
        self.play_thread.start()


# =============================================================================
# SYNTH ENGINE
# =============================================================================

class SynthEngine:
    """
    Core audio engine.

    Manages all active notes, calculates envelopes, mixes oscillators,
    and applies effects. audio_callback is called by sounddevice
    several hundred times per second — keep it fast and allocation-free.
    """

    def __init__(self, config: SynthConfig, timbres: TimbreManager):
        self.config  = config
        self.timbres = timbres

        # Counts total samples rendered — keeps LFO phase continuous across blocks
        self.global_time = 0

        # Which octave shift is active (set by number keys 1-6)
        self.current_octave = 0

        # When True, notes keep sounding after key release (piano pedal behaviour)
        self.sustain_active = False

        # ── Vibrato (pitch wobble) ─────────────────────────────────────────────
        # See GUIDE.txt to understand these values and how to change them safely.
        self.vibrato_rate  = 5.0    # wobble speed in Hz  (try 3.0-8.0)
        self.vibrato_depth = 0.0    # wobble width        (0 = off, max 0.05)
        self.vibrato_speed = 2.0    # ramp speed when holding key 7/8

        # ── Tremolo (volume wobble) ────────────────────────────────────────────
        # See GUIDE.txt to understand these values and how to change them safely.
        self.tremolo_rate  = 5.0    # pulse speed in Hz   (try 3.0-10.0)
        self.tremolo_depth = 0.0    # pulse depth         (0 = off, max 1.0)
        self.tremolo_speed = 2.0    # ramp speed when holding key 9/0

        # Key-hold flags — set True while user holds a ramp key
        self.vibrato_up   = False
        self.vibrato_down = False
        self.tremolo_up   = False
        self.tremolo_down = False

        # ── Note storage ──────────────────────────────────────────────────────
        self.active_notes    = {}   # source_key -> note dict
        self.pressed_sources = set()
        self.notes_lock      = threading.Lock()

        # ── ADSR presets ──────────────────────────────────────────────────────
        self.base_adsr = (
            config.attack_time,
            config.decay_time,
            config.sustain_level,
            config.release_time,
        )
        self.adsr_presets = [
            ("original", *self.base_adsr),
            ("pluck",    0.002, 0.08, 0.20, 0.08),
            ("pad",      0.250, 0.40, 0.80, 0.60),
            ("organ",    0.001, 0.01, 1.00, 0.02),
        ]
        self.preset_index = 0

        # ── Delay circular buffer ─────────────────────────────────────────────
        delay_samples     = max(1, int(config.sample_rate * config.delay_time))
        self.delay_buffer = np.zeros(delay_samples, dtype=np.float32)
        self.delay_index  = 0

    # ── Timbre / ADSR controls ────────────────────────────────────────────────

    def set_timbre(self, timbre_name: str):
        """Switch the active timbre by name (used during playback)."""
        if timbre_name in self.timbres.timbres:
            self.timbres.index = self.timbres.timbres.index(timbre_name)
            print(f"Timbre for new notes: {self.timbres.current}")

    def cycle_adsr_preset(self):
        """Step through built-in ADSR presets and apply immediately."""
        self.preset_index = (self.preset_index + 1) % len(self.adsr_presets)
        name, a, d, s, r = self.adsr_presets[self.preset_index]
        self.config.attack_time   = max(a, 0.002)
        self.config.decay_time    = max(d, 0.005)
        self.config.sustain_level = max(0.0, min(s, 1.0))
        self.config.release_time  = max(r, 0.005)
        print(
            f"ADSR preset: {name} | "
            f"A:{self.config.attack_time} "
            f"D:{self.config.decay_time} "
            f"S:{self.config.sustain_level} "
            f"R:{self.config.release_time}"
        )

    def toggle_adsr(self):
        """Toggle ADSR processing on or off."""
        self.config.adsr_enabled = not self.config.adsr_enabled
        print(f"ADSR: {'ON' if self.config.adsr_enabled else 'OFF'}")

    def toggle_delay(self):
        """Toggle the delay/reverb effect."""
        self.config.delay_enabled = not self.config.delay_enabled
        print(f"Delay/Reverb: {'ON' if self.config.delay_enabled else 'OFF'}")

    # ── Frequency conversion ──────────────────────────────────────────────────

    def step_to_frequency(self, step: int) -> float:
        """
        Convert a 31-EDO step offset to Hz.
        Formula: freq = base_freq * 2^(step / steps_per_octave)
        Step 0 = base_freq. Step 31 = one octave up.
        """
        return self.config.base_freq * (2 ** (step / self.config.steps_per_octave))

    # ── Envelope ──────────────────────────────────────────────────────────────

    def start_release(self, note: dict):
        """Begin the release phase of a note if not already releasing."""
        if note["env_stage"] != "release":
            note["env_stage"] = "release"

    def update_envelope(self, note: dict, dt: float):
        """
        Advance one note's ADSR state forward by dt seconds.

        Stages:
          attack  -> level rises from 0 to velocity
          decay   -> level falls from velocity down to sustain * velocity
          sustain -> level held while key is down
          release -> level falls to 0 after key release
        """
        if not self.config.adsr_enabled:
            note["env_level"] = note["velocity"]
            note["env_stage"] = "sustain"
            return

        stage    = note["env_stage"]
        level    = note["env_level"]
        velocity = note["velocity"]
        a = self.config.attack_time
        d = self.config.decay_time
        s = self.config.sustain_level * velocity
        r = self.config.release_time

        if stage == "attack":
            # Rise by dt/attack_time each block; cap at velocity
            level = 1.0 if a <= 0 else level + dt / max(a, 1e-9)
            if level >= velocity:
                level = velocity
                note["env_stage"] = "decay"

        elif stage == "decay":
            target = s
            if d <= 0:
                level = target
                note["env_stage"] = "sustain"
            else:
                # Fall toward sustain level
                level -= dt * (velocity - target) / max(d, 1e-9)
                if level <= target:
                    level = target
                    note["env_stage"] = "sustain"

        elif stage == "sustain":
            level = s
            # Move to release when key is up and sustain pedal is off
            if not note["held"] and not self.sustain_active:
                note["env_stage"] = "release"

        elif stage == "release":
            if r <= 0:
                level = 0.0
            else:
                # Fall from the level captured at release start
                level -= dt * note["release_start_level"] / max(r, 1e-9)
                if level <= 0.0:
                    level = 0.0

        # Hard clamp to valid range
        note["env_level"] = 0.0 if level < 0.0 else (1.0 if level > 1.0 else level)

    # ── Note on / off / sustain ───────────────────────────────────────────────

    def note_on(self, source: str, freq: float, timbre: str, velocity: float = 1.0):
        """
        Start a new note.
        source is the key character used as a unique identifier so the same key
        cannot trigger duplicate notes if the keyboard repeats the press event.
        """
        if source in self.pressed_sources:
            return
        self.pressed_sources.add(source)
        with self.notes_lock:
            self.active_notes[source] = {
                "freq":                freq,
                "phase":               0.0,   # oscillator phase accumulator (cycles)
                "timbre":              timbre,
                "env_stage":           "attack" if self.config.adsr_enabled else "sustain",
                "env_level":           0.0 if self.config.adsr_enabled else velocity,
                "held":                True,
                "release_start_level": 0.0,
                "velocity":            velocity,
            }

    def note_off(self, source: str):
        """
        Release a note.
        With ADSR on: note enters release phase and fades out naturally.
        With ADSR off: note stops immediately.
        If sustain pedal is active: note keeps sounding until pedal released.
        """
        self.pressed_sources.discard(source)
        with self.notes_lock:
            note = self.active_notes.get(source)
            if note is None:
                return
            note["held"] = False
            if not self.sustain_active:
                if self.config.adsr_enabled:
                    note["release_start_level"] = note["env_level"]
                    self.start_release(note)
                else:
                    del self.active_notes[source]

    def set_sustain(self, active: bool):
        """
        Set sustain to an explicit state.
        Using set_sustain(True/False) instead of a toggle means recorded
        playback can restore the exact state reliably.
        """
        if self.sustain_active == active:
            return
        self.sustain_active = active
        print(f"Sustain: {'ON' if active else 'OFF'}")
        if not active:
            # Pedal released — start release on any notes no longer held
            with self.notes_lock:
                dead = []
                for key, note in self.active_notes.items():
                    if not note["held"]:
                        if self.config.adsr_enabled:
                            note["release_start_level"] = note["env_level"]
                            self.start_release(note)
                        else:
                            dead.append(key)
                for key in dead:
                    del self.active_notes[key]

    def toggle_sustain(self):
        """Flip the sustain state (called on Shift key press)."""
        self.set_sustain(not self.sustain_active)

    # ── Delay effect ─────────────────────────────────────────────────────────

    def apply_delay(self, block: np.ndarray) -> np.ndarray:
        """
        Simple feedback comb-filter delay using a circular buffer.

        For each sample:
          1. Read the delayed sample from the buffer.
          2. Mix dry + delayed signals (delay_mix controls blend).
          3. Write dry + scaled echo back to buffer (creates repeating tail).
        """
        out          = np.copy(block)
        delay_buffer = self.delay_buffer
        delay_len    = len(delay_buffer)
        delay_index  = self.delay_index
        mix          = self.config.delay_mix
        feedback     = self.config.delay_feedback

        for i in range(len(block)):
            delayed            = delay_buffer[delay_index]
            out[i]             = block[i] * (1.0 - mix) + delayed * mix
            delay_buffer[delay_index] = block[i] + delayed * feedback
            delay_index += 1
            if delay_index >= delay_len:
                delay_index = 0

        self.delay_index = delay_index
        return out

    # ── Audio callback ────────────────────────────────────────────────────────

    def audio_callback(self, outdata: np.ndarray, frames: int, time_info, status):
        """
        Real-time audio generation — called by sounddevice every ~11ms.

        Steps each call:
          1. Build per-sample time axis for continuous LFO phase.
          2. Compute vibrato and tremolo LFO arrays for the whole block.
          3. Update modulation depths if ramp keys are held.
          4. Advance every note's envelope, synthesise waveform, sum voices.
          5. Apply delay if enabled.
          6. Hard-clip to +/-1.0 to prevent DAC overload.
          7. Write result to output buffer.
        """
        if status:
            print(status)

        # Cache to locals — avoids repeated attribute lookups in the inner loop
        cfg       = self.config
        sr        = cfg.sample_rate
        amplitude = cfg.amplitude
        make_wave = self.timbres.make_wave

        block    = np.zeros(frames, dtype=np.float32)
        t_global = (self.global_time + np.arange(frames)) / sr

        # LFO arrays — one value per sample keeps modulation smooth
        vibrato_lfo = np.sin(2 * np.pi * self.vibrato_rate * t_global)
        tremolo_lfo = np.sin(2 * np.pi * self.tremolo_rate * t_global)

        # dt = seconds this block represents (used for envelope + depth ramps)
        dt = frames / sr

        # Ramp modulation depths while the user holds the control keys
        if self.vibrato_up:   self.vibrato_depth += self.vibrato_speed * dt
        if self.vibrato_down: self.vibrato_depth -= self.vibrato_speed * dt
        if self.tremolo_up:   self.tremolo_depth += self.tremolo_speed * dt
        if self.tremolo_down: self.tremolo_depth -= self.tremolo_speed * dt

        # Hard limits — vibrato max 5% freq deviation, tremolo max full swing
        self.vibrato_depth = float(np.clip(self.vibrato_depth, 0.0, 0.05))
        self.tremolo_depth = float(np.clip(self.tremolo_depth, 0.0, 1.0))

        vibrato_depth  = self.vibrato_depth
        tremolo_depth  = self.tremolo_depth
        tremolo_active = tremolo_depth > 0.0

        with self.notes_lock:
            dead = []
            for key, note in self.active_notes.items():
                self.update_envelope(note, dt)

                # Remove notes whose release tail has fully decayed
                if cfg.adsr_enabled:
                    if note["env_stage"] == "release" and note["env_level"] <= 0.0:
                        dead.append(key)
                        continue
                else:
                    if not note["held"] and not self.sustain_active:
                        dead.append(key)
                        continue

                # Oscillator: apply per-sample vibrato then integrate to phase
                freq_mod   = note["freq"] * (1.0 + vibrato_depth * vibrato_lfo)
                phase_inc  = freq_mod / sr
                phase_array = note["phase"] + np.cumsum(phase_inc)
                wave        = make_wave(phase_array, note["timbre"])
                # Store last phase for seamless continuation next block
                note["phase"] = phase_array[-1]

                voice = amplitude * note["env_level"] * wave
                if tremolo_active:
                    # Tremolo: modulate amplitude with LFO
                    voice *= 1.0 + tremolo_depth * tremolo_lfo

                block += voice

            for key in dead:
                del self.active_notes[key]

        if cfg.delay_enabled:
            block = self.apply_delay(block)

        # In-place clip avoids allocating a new array
        np.clip(block, -1.0, 1.0, out=block)
        self.global_time += frames
        outdata[:] = block.reshape(-1, 1)


# =============================================================================
# KEYBOARD CONTROLLER
# =============================================================================

class KeyboardController:
    """
    Translates physical keyboard events into synth and recorder actions.
    All note logic goes through on_press / on_release so the audio thread
    never touches pynput directly.
    """

    def __init__(
        self,
        synth:    SynthEngine,
        keymaps:  KeymapManager,
        timbres:  TimbreManager,
        recorder: EventRecorder,
    ):
        self.synth    = synth
        self.keymaps  = keymaps
        self.timbres  = timbres
        self.recorder = recorder

        # Maps number keys 1-6 to octave offsets (-2 through +3)
        self.octave_map = {"1": -2, "2": -1, "3": 0, "4": 1, "5": 2, "6": 3}

    def get_char(self, key) -> str | None:
        """Safely extract a lowercase character from a pynput key event."""
        try:
            return key.char.lower() if key.char is not None else None
        except AttributeError:
            return None

    def print_help(self):
        """Print the full control reference plus current live synth state."""
        cfg = self.synth.config
        print("\n" + "=" * 48)
        print("  HELP")
        print("=" * 48)
        print("  NOTES")
        print("  Z to [        Play notes from active keymap")
        print("  1 - 6         Set octave  (-2 to +3)")
        print("  ENTER         Swap keymap")
        print("  \'             Cycle timbre")
        print("")
        print("  MODULATION  (hold to ramp up/down)")
        print("  8 / 7         Vibrato depth  Up / Down")
        print("  0 / 9         Tremolo depth  Up / Down")
        print("")
        print("  ENVELOPE & EFFECTS")
        print("  SHIFT         Toggle sustain")
        print("  -             Toggle ADSR on/off")
        print("  =             Cycle ADSR preset")
        print("  ]             Toggle delay/reverb")
        print("")
        print("  RECORDING")
        print("  TAB           Start / stop recording")
        print(r"  \             Playback once")
        print("  `             Toggle loop playback")
        print("")
        print("  RIGHT ARROW   Show this help menu")
        print("  ESC           Quit")
        print("=" * 48)
        print(f"  Keymap  : {self.keymaps.current_name}")
        print(f"  Timbre  : {self.timbres.current}")
        print(f"  Octave  : {self.synth.current_octave:+d}")
        print(
            f"  ADSR    : {'ON' if cfg.adsr_enabled else 'OFF'}"
            f"  A:{cfg.attack_time:.3f}s  D:{cfg.decay_time:.3f}s"
            f"  S:{cfg.sustain_level:.2f}  R:{cfg.release_time:.3f}s"
        )
        print(f"  Delay   : {'ON' if cfg.delay_enabled else 'OFF'}")
        print(f"  Sustain : {'ON' if self.synth.sustain_active else 'OFF'}")
        print(
            f"  Vibrato : depth={self.synth.vibrato_depth:.3f}"
            f"  rate={self.synth.vibrato_rate:.1f} Hz"
        )
        print(
            f"  Tremolo : depth={self.synth.tremolo_depth:.3f}"
            f"  rate={self.synth.tremolo_rate:.1f} Hz\n"
        )

    def on_press(self, key):
        """Handle a key press — route to the correct synth action."""

        # ── Special / function keys ──────────────────────────────────────────
        # Key.right has no .char attribute so must be checked here before
        # get_char() is called — otherwise it would silently fall through.
        if key == keyboard.Key.right:
            self.print_help()
            return

        if key == keyboard.Key.enter:
            self.keymaps.next_keymap()
            return

        if key == keyboard.Key.esc:
            print("--- Prog:End ---")
            return False  # Returning False stops the pynput listener

        if key == keyboard.Key.tab:
            self.recorder.toggle_record()
            return

        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self.synth.toggle_sustain()
            self.recorder.log("sustain", {"active": self.synth.sustain_active})
            return

        # ── Printable character keys ─────────────────────────────────────────
        k = self.get_char(key)
        if k is None:
            return

        if k == "\'":
            self.timbres.next()
            self.recorder.log("timbre", {"timbre": self.timbres.current})
            return
        if k == "-":
            self.synth.toggle_adsr()
            return
        if k == "=":
            self.synth.cycle_adsr_preset()
            return
        if k == "]":
            self.synth.toggle_delay()
            return
        if k == "\\":
            self.recorder.playback(self.synth)
            return
        if k == "`":
            self.recorder.toggle_loop(self.synth)
            return

        # Vibrato depth ramps — held keys increase / decrease depth continuously
        if k == "8":
            self.synth.vibrato_up = True
            return
        if k == "7":
            self.synth.vibrato_down = True
            return

        # Tremolo depth ramps
        if k == "0":
            self.synth.tremolo_up = True
            return
        if k == "9":
            self.synth.tremolo_down = True
            return

        # Octave selection
        if k in self.octave_map:
            self.synth.current_octave = self.octave_map[k]
            print(f"Octave set to: {self.synth.current_octave:+d}")
            return

        # ── Note trigger ─────────────────────────────────────────────────────
        step = self.keymaps.get_step(k)
        if step is not None:
            total_step = (
                step + self.synth.current_octave * self.synth.config.steps_per_octave
            )
            freq   = self.synth.step_to_frequency(total_step)
            timbre = self.timbres.current
            self.synth.note_on(k, freq, timbre, 1.0)
            self.recorder.log("note_on", {
                "source":   k,
                "freq":     freq,
                "timbre":   timbre,
                "velocity": 1.0,
            })

    def on_release(self, key):
        """Handle a key release — stop notes and modulation ramps."""

        # Shift release does not affect sustain (sustain toggles on press only)
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            return

        k = self.get_char(key)
        if k is None:
            return

        # Stop vibrato / tremolo ramps when control keys are released
        if k == "8": self.synth.vibrato_up   = False; return
        if k == "7": self.synth.vibrato_down  = False; return
        if k == "0": self.synth.tremolo_up    = False; return
        if k == "9": self.synth.tremolo_down  = False; return

        # Note off for any mapped note key
        step = self.keymaps.get_step(k)
        if step is not None:
            self.synth.note_off(k)
            self.recorder.log("note_off", {"source": k})


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    """Initialise all components, open the audio stream, and start listening."""
    script_folder = os.path.dirname(os.path.abspath(__file__))
    json_path     = os.path.join(script_folder, "keymaps.json")

    config   = SynthConfig()
    keymaps  = KeymapManager(json_path, default_name="Asc")
    timbres  = TimbreManager()
    synth    = SynthEngine(config, timbres)
    recorder = EventRecorder()
    controls = KeyboardController(synth, keymaps, timbres, recorder)

    stream = sd.OutputStream(
        channels=1,
        callback=synth.audio_callback,
        samplerate=config.sample_rate,
        blocksize=config.block_size,
    )

    print("=" * 43)
    print(f"||{"31-EDO Microtonal Synth" : ^39}||")
    print("=" * 43)
    print("Press RIGHT ARROW for the full help menu.")
    print("")
    print("Quick reference:")
    print("  Z to [    Play notes   |  \'   Change timbre")
    print("  1-6       Set octave   |  -    Toggle ADSR")
    print("  SHIFT     Sustain      |  ]    Toggle delay")
    print("  8/7       Vibrato +/-  |  0/9  Tremolo +/-")
    print("  TAB       Record       |  ESC  Quit")
    print(f"\nTimbre : {timbres.current}")
    print(
        f"ADSR   : "
        f"A:{config.attack_time}s  "
        f"D:{config.decay_time}s  "
        f"S:{config.sustain_level}  "
        f"R:{config.release_time}s"
    )
    print("=" * 43 + "\n")

    with stream:
        with keyboard.Listener(
            on_press=controls.on_press,
            on_release=controls.on_release,
        ) as listener:
            listener.join()


if __name__ == "__main__":
    main()