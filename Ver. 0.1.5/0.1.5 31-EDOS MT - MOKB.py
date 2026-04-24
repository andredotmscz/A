import json
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from pynput import keyboard


@dataclass
class SynthConfig:
    sample_rate: int = 44100
    base_freq: float = 440.0
    amplitude: float = 0.18
    steps_per_octave: int = 31
    block_size: int = 512

    attack_time: float = 0.02
    decay_time: float = 0.15
    sustain_level: float = 0.70
    release_time: float = 0.25

    delay_enabled: bool = False
    delay_time: float = 0.22
    delay_feedback: float = 0.35
    delay_mix: float = 0.22

    adsr_enabled: bool = True


class KeymapManager:
    def __init__(self, json_path: str, default_name: str = "Asc"):
        with open(json_path, "r") as book:
            self.all_keymaps = json.load(book)
        if default_name not in self.all_keymaps:
            default_name = list(self.all_keymaps.keys())[0]
        self.current_name = default_name

    @property
    def current_map(self):
        return self.all_keymaps[self.current_name]

    def next_keymap(self):
        names = list(self.all_keymaps.keys())
        idx = names.index(self.current_name)
        self.current_name = names[(idx + 1) % len(names)]
        print(f"Switched to keymap: {self.current_name}")

    def get_step(self, key_char: str):
        return self.current_map.get(key_char)


class TimbreManager:
    def __init__(self):
        self.timbres = ["sine", "warm", "bright", "hollow", "square"]
        self.index = 0

    @property
    def current(self):
        return self.timbres[self.index]

    def next(self):
        self.index = (self.index + 1) % len(self.timbres)
        print(f"Timbre for new notes: {self.current}")

    def make_wave(self, phase_array, timbre):
        base = 2 * np.pi * phase_array
        if timbre == "sine":
            return np.sin(base)
        if timbre == "warm":
            return (
                1.0 * np.sin(base) +
                0.3 * np.sin(2 * base) +
                0.15 * np.sin(3 * base)
            ) * 0.7
        if timbre == "bright":
            return (
                1.0 * np.sin(base) +
                0.7 * np.sin(2 * base) +
                0.5 * np.sin(3 * base) +
                0.3 * np.sin(4 * base)
            ) * 0.45
        if timbre == "hollow":
            return (
                1.0 * np.sin(base) +
                0.5 * np.sin(3 * base) +
                0.25 * np.sin(5 * base)
            ) * 0.6
        if timbre == "square":
            return np.sign(np.sin(base)) * 0.4
        return np.sin(base)


class EventRecorder:
    def __init__(self):
        self.recording = False
        self.playing = False
        self.looping = False
        self.events = []
        self.record_start = 0.0
        self.play_thread = None
        self.stop_event = threading.Event()

    def toggle_record(self):
        self.recording = not self.recording
        if self.recording:
            self.events = []
            self.record_start = time.time()
            print("Recording: ON")
        else:
            print(f"Recording: OFF ({len(self.events)} events)")

    def log(self, kind, payload):
        if not self.recording:
            return
        self.events.append({
            "time": time.time() - self.record_start,
            "kind": kind,
            "payload": payload,
        })

    def _play_events_once(self, synth):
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
            kind = event["kind"]
            payload = event["payload"]
            if kind == "note_on":
                synth.note_on(payload["source"], payload["freq"], payload["timbre"], payload.get("velocity", 1.0))
            elif kind == "note_off":
                synth.note_off(payload["source"])
            elif kind == "timbre":
                synth.set_timbre(payload["timbre"])

    def playback(self, synth):
        if self.looping:
            print("Playback blocked: loop playback is active")
            return
        if self.playing or not self.events:
            if not self.events:
                print("Playback: no recorded events")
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


class SynthEngine:
    def __init__(self, config: SynthConfig, timbres: TimbreManager):
        self.config = config
        self.timbres = timbres
        self.global_time = 0
        self.current_octave = 0
        self.sustain_active = False
        self.vibrato_rate = 5.0
        self.vibrato_depth = 0.0
        self.tremolo_rate = 5.0
        self.tremolo_depth = 0.0
        self.vibrato_up = False
        self.vibrato_down = False
        self.tremolo_up = False
        self.tremolo_down = False
        self.vibrato_speed = 2.0
        self.tremolo_speed = 2.0
        self.active_notes = {}
        self.pressed_sources = set()
        self.notes_lock = threading.Lock()
        self.base_adsr = (
            self.config.attack_time,
            self.config.decay_time,
            self.config.sustain_level,
            self.config.release_time,
        )
        self.adsr_presets = [
            ("original", *self.base_adsr),
            ("pluck", 0.002, 0.08, 0.20, 0.08),
            ("pad", 0.25, 0.40, 0.80, 0.60),
            ("organ", 0.001, 0.01, 1.00, 0.02),
        ]
        self.preset_index = 0
        delay_samples = max(1, int(self.config.sample_rate * self.config.delay_time))
        self.delay_buffer = np.zeros(delay_samples, dtype=np.float32)
        self.delay_index = 0

    def set_timbre(self, timbre_name):
        if timbre_name in self.timbres.timbres:
            self.timbres.index = self.timbres.timbres.index(timbre_name)
            print(f"Timbre for new notes: {self.timbres.current}")

    def cycle_adsr_preset(self):
        self.preset_index = (self.preset_index + 1) % len(self.adsr_presets)
        name, a, d, s, r = self.adsr_presets[self.preset_index]
        self.config.attack_time = a
        self.config.decay_time = d
        self.config.sustain_level = s
        self.config.release_time = r
        print(f"ADSR preset: {name} | A:{a} D:{d} S:{s} R:{r}")

    def toggle_adsr(self):
        self.config.adsr_enabled = not self.config.adsr_enabled
        print(f"ADSR: {'ON' if self.config.adsr_enabled else 'OFF'}")

    def toggle_delay(self):
        self.config.delay_enabled = not self.config.delay_enabled
        print(f"Delay/Reverb: {'ON' if self.config.delay_enabled else 'OFF'}")

    def step_to_frequency(self, step):
        return self.config.base_freq * (2 ** (step / self.config.steps_per_octave))

    def start_release(self, note):
        if note["env_stage"] != "release":
            note["env_stage"] = "release"

    def update_envelope(self, note, dt):
        if not self.config.adsr_enabled:
            note["env_level"] = note.get("velocity", 1.0)
            note["env_stage"] = "sustain"
            return

        stage = note["env_stage"]
        level = note["env_level"]
        a = self.config.attack_time
        d = self.config.decay_time
        s = self.config.sustain_level * note.get("velocity", 1.0)
        r = self.config.release_time

        if stage == "attack":
            level = 1.0 if a <= 0 else level + dt / a
            if level >= note.get("velocity", 1.0):
                level = note.get("velocity", 1.0)
                note["env_stage"] = "decay"
        elif stage == "decay":
            target = s
            if d <= 0:
                level = target
                note["env_stage"] = "sustain"
            else:
                level -= dt * (note.get("velocity", 1.0) - target) / d
                if level <= target:
                    level = target
                    note["env_stage"] = "sustain"
        elif stage == "sustain":
            level = s
            if not note["held"] and not self.sustain_active:
                note["env_stage"] = "release"
        elif stage == "release":
            if r <= 0:
                level = 0.0
            else:
                level -= dt * note["release_start_level"] / r
                if level <= 0:
                    level = 0.0
        note["env_level"] = max(0.0, min(1.0, level))

    def note_on(self, source, freq, timbre, velocity=1.0):
        if source in self.pressed_sources:
            return
        self.pressed_sources.add(source)
        with self.notes_lock:
            self.active_notes[source] = {
                "freq": freq,
                "phase": 0.0,
                "timbre": timbre,
                "env_stage": "attack" if self.config.adsr_enabled else "sustain",
                "env_level": 0.0 if self.config.adsr_enabled else velocity,
                "held": True,
                "release_start_level": 0.0,
                "velocity": velocity,
            }

    def note_off(self, source):
        self.pressed_sources.discard(source)
        with self.notes_lock:
            if source in self.active_notes:
                self.active_notes[source]["held"] = False
                if not self.sustain_active:
                    if self.config.adsr_enabled:
                        self.active_notes[source]["release_start_level"] = self.active_notes[source]["env_level"]
                        self.start_release(self.active_notes[source])
                    else:
                        del self.active_notes[source]

    def toggle_sustain(self):
        self.sustain_active = not self.sustain_active
        print(f"Sustain: {'ON' if self.sustain_active else 'OFF'}")
        if not self.sustain_active:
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

    def apply_delay(self, block):
        out = np.copy(block)
        for i in range(len(block)):
            delayed = self.delay_buffer[self.delay_index]
            out[i] = block[i] * (1 - self.config.delay_mix) + delayed * self.config.delay_mix
            self.delay_buffer[self.delay_index] = block[i] + delayed * self.config.delay_feedback
            self.delay_index = (self.delay_index + 1) % len(self.delay_buffer)
        return out

    def audio_callback(self, outdata, frames, time_info, status):
        if status:
            print(status)
        block = np.zeros(frames, dtype=np.float32)
        t_global = (self.global_time + np.arange(frames)) / self.config.sample_rate
        vibrato_lfo = np.sin(2 * np.pi * self.vibrato_rate * t_global)
        tremolo_lfo = np.sin(2 * np.pi * self.tremolo_rate * t_global)
        dt = frames / self.config.sample_rate

        if self.vibrato_up:
            self.vibrato_depth += self.vibrato_speed * dt
        if self.vibrato_down:
            self.vibrato_depth -= self.vibrato_speed * dt
        if self.tremolo_up:
            self.tremolo_depth += self.tremolo_speed * dt
        if self.tremolo_down:
            self.tremolo_depth -= self.tremolo_speed * dt

        self.vibrato_depth = np.clip(self.vibrato_depth, 0, 0.05)
        self.tremolo_depth = np.clip(self.tremolo_depth, 0, 1)

        with self.notes_lock:
            dead = []
            for key, note in list(self.active_notes.items()):
                self.update_envelope(note, dt)
                if self.config.adsr_enabled:
                    if note["env_stage"] == "release" and note["env_level"] <= 0.0:
                        dead.append(key)
                        continue
                else:
                    if not note["held"] and not self.sustain_active:
                        dead.append(key)
                        continue

                freq = note["freq"]
                phase = note["phase"]
                freq_mod = freq * (1 + self.vibrato_depth * vibrato_lfo)
                phase_inc = freq_mod / self.config.sample_rate
                phase_array = phase + np.cumsum(phase_inc)
                wave = self.timbres.make_wave(phase_array, note["timbre"])
                note["phase"] = phase_array[-1]
                env = note["env_level"]
                if self.tremolo_depth > 0:
                    amp_mod = 1.0 + self.tremolo_depth * tremolo_lfo
                    block += self.config.amplitude * env * amp_mod * wave
                else:
                    block += self.config.amplitude * env * wave
            for key in dead:
                del self.active_notes[key]

        if self.config.delay_enabled:
            block = self.apply_delay(block)

        block = np.clip(block, -1.0, 1.0)
        self.global_time += frames
        outdata[:] = block.reshape(-1, 1)


class KeyboardController:
    def __init__(self, synth, keymaps, timbres, recorder):
        self.synth = synth
        self.keymaps = keymaps
        self.timbres = timbres
        self.recorder = recorder
        self.octave_map = {'1': -2, '2': -1, '3': 0, '4': 1, '5': 2, '6': 3}

    def get_char(self, key):
        try:
            return key.char.lower() if key.char is not None else None
        except AttributeError:
            return None

    def on_press(self, key):
        if key == keyboard.Key.enter:
            self.keymaps.next_keymap()
            return
        if key == keyboard.Key.esc:
            print("--- Prog:End ---")
            return False
        if key == keyboard.Key.tab:
            self.recorder.toggle_record()
            return
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self.synth.toggle_sustain()
            return

        k = self.get_char(key)
        if k is None:
            return
        if k == "'":
            self.timbres.next()
            self.recorder.log("timbre", {"timbre": self.timbres.current})
            return
        if k == '-':
            self.synth.toggle_adsr()
            return
        if k == '=':
            self.synth.cycle_adsr_preset()
            return
        if k == ']':
            self.synth.toggle_delay()
            return
        if k == '\\':
            self.recorder.playback(self.synth)
            return
        if k == '`':
            self.recorder.toggle_loop(self.synth)
            return
        if k == '8':
            self.synth.vibrato_up = True
            return
        if k == '7':
            self.synth.vibrato_down = True
            return
        if k == '0':
            self.synth.tremolo_up = True
            return
        if k == '9':
            self.synth.tremolo_down = True
            return
        if k in self.octave_map:
            self.synth.current_octave = self.octave_map[k]
            print(f"Octave set to: {self.synth.current_octave}")
            return

        step = self.keymaps.get_step(k)
        if step is not None:
            total_step = step + self.synth.current_octave * self.synth.config.steps_per_octave
            freq = self.synth.step_to_frequency(total_step)
            self.synth.note_on(k, freq, self.timbres.current, 1.0)
            self.recorder.log("note_on", {"source": k, "freq": freq, "timbre": self.timbres.current, "velocity": 1.0})

    def on_release(self, key):
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            return
        k = self.get_char(key)
        if k is None:
            return
        if k == '8':
            self.synth.vibrato_up = False
            return
        if k == '7':
            self.synth.vibrato_down = False
            return
        if k == '0':
            self.synth.tremolo_up = False
            return
        if k == '9':
            self.synth.tremolo_down = False
            return
        step = self.keymaps.get_step(k)
        if step is not None:
            self.synth.note_off(k)
            self.recorder.log("note_off", {"source": k})


def main():
    script_folder = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_folder, "keymaps.json")

    config = SynthConfig()
    keymaps = KeymapManager(json_path, default_name="Asc")
    timbres = TimbreManager()
    synth = SynthEngine(config, timbres)
    recorder = EventRecorder()
    controls = KeyboardController(synth, keymaps, timbres, recorder)

    stream = sd.OutputStream(
        channels=1,
        callback=synth.audio_callback,
        samplerate=config.sample_rate,
        blocksize=config.block_size,
    )

    print("--- Class-Based 31-EDO Microtonal Synth ---")
    print("Controls:")
    print("- Z to [: Play notes from keymap")
    print("- ENTER: Swap keymaps")
    print("- ': Switch timbre for new notes")
    print("- - : Toggle ADSR on/off")
    print("- = : Cycle ADSR presets (original/pluck/pad/organ)")
    print("- 1 to 6: Set octave (-2 to +3)")
    print("- SHIFT: Sustain notes")
    print("- TAB: Start/stop recording")
    print(r"- \: Playback recording once")
    print("- ` : Toggle loop playback on/off")
    print("- 7 or 8: Vibrato Down / Up (hold)")
    print("- 9 or 0: Tremolo Down / Up (hold)")
    print("- ]: Toggle delay/reverb")
    print("- ESC: Quit")
    print(f"Current timbre for new notes: {timbres.current}")
    print(f"ADSR = A:{config.attack_time}s D:{config.decay_time}s S:{config.sustain_level} R:{config.release_time}s")

    with stream:
        with keyboard.Listener(on_press=controls.on_press, on_release=controls.on_release) as listener:
            listener.join()


if __name__ == "__main__":
    main()