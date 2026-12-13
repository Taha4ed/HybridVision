from pathlib import Path
import math
import sqlite3
from tkinter import filedialog, messagebox
import profiles
import json
import tkinter as tk
from time import monotonic

import customtkinter as ui
import cv2
from PIL import Image, ImageTk

from trials import Trial

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "profile.sqlite"
POSES = ("Look straight ahead", "Turn slightly right", "Turn slightly left", "Look slightly down", "Look slightly up")

from boundary import BoundaryHistory, screen_boundary
from liveness import Liveness, LiveDecision
from challenge import Challenge
from recognition import BLUR_LIMIT, Scores, WINDOW, load_profile, sharpness
import face as face_model


INK = "#182134"
MUTED = "#52647B"
PREVIEW = "#182334"


class Panel(ui.CTk):
    def __init__(self):
        super().__init__(fg_color="#F1F3F7")
        self.camera = self.timer = self.engines = None
        self.challenge = Challenge()
        self.live_model = None
        self.live_decision = LiveDecision()
        self.boundary_history = BoundaryHistory()
        self.last_frame = None
        self.boundary = None
        self.scores = Scores(face_model.THRESHOLD)
        self.trial = None
        self.finished = None
        self.video_path = None
        self.title("HybridVision")
        self.geometry("1090x725")
        self.minsize(865, 610)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.db = sqlite3.connect(PROFILE)
        profiles.initialize(self.db)
        self.recording = False
        self.tabs = ui.CTkSegmentedButton(self, values=["Enrollment", "Trial", "Reports"],
                                          command=self.switch, height=40, corner_radius=14)
        self.tabs.grid(row=0, column=0, sticky="ew", padx=24, pady=15)
        self.clock = ui.CTkLabel(self, text="Ready", font=("Segoe UI", 15), text_color=MUTED)
        self.clock.grid(row=0, column=1, sticky="e", padx=28)
        preview = ui.CTkFrame(self, fg_color=PREVIEW, corner_radius=20)
        self.preview = preview
        preview.grid(row=1, column=0, sticky="nsew", padx=(24, 12), pady=(0, 24))
        self.screen = tk.Label(preview, bg=PREVIEW, fg="#D7E4F9", bd=0,
                               font=("Segoe UI", 18), text="Choose a source")
        self.screen.place(relx=.5, rely=.5, anchor="center", relwidth=.96, relheight=.92)

        controls = ui.CTkFrame(self, fg_color="white", corner_radius=18)
        controls.grid(row=2, columnspan=2, sticky="ew", padx=24, pady=(0, 18))
        controls.grid_columnconfigure(2, weight=1)
        self.source = ui.CTkSegmentedButton(controls, values=["Camera", "Video"], height=36,
                                               command=self.source_changed)
        self.source.grid(row=0, column=0, padx=(16, 8), pady=(12, 5))
        self.source.set("Camera")
        self.choose = ui.CTkButton(controls, text="Choose file", command=self.choose_video,
                                   width=104, height=36, state="disabled")
        self.choose.grid(row=0, column=1, padx=4, pady=(12, 5))
        self.scenario = ui.CTkOptionMenu(controls, values=["Live", "Print", "Screen replay"], height=36)
        self.scenario.grid(row=0, column=2, padx=10, pady=(12, 5), sticky="ew")
        self.action = ui.CTkButton(controls, text="Start trial", command=self.toggle,
                                   height=36, corner_radius=12, fg_color="#2965ED")
        self.action.grid(row=0, column=3, padx=4, pady=(12, 5))
        self.save = ui.CTkButton(controls, text="Save JSON", command=self.export,
                                 width=115, height=36, state="disabled")
        self.save.grid(row=0, column=4, padx=(4, 16), pady=(12, 5))
        self.note = ui.CTkLabel(controls, text="", text_color=MUTED, anchor="w",
                                font=("Segoe UI", 14), wraplength=770, justify="left")
        self.note.grid(row=1, columnspan=5, padx=16, pady=(0, 8), sticky="ew")
        card = ui.CTkFrame(self, width=300, fg_color="white", corner_radius=20)
        card.grid(row=1, column=1, sticky="ns", padx=(0, 24), pady=(0, 24))
        card.grid_propagate(False)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(10, weight=1)
        self.match_status = self.add_result(card, 0, "Face match")
        self.motion_status = self.add_result(card, 2, "Motion challenge")
        self.live_status = self.add_result(card, 4, "Passive liveness")
        self.boundary_status = self.add_result(card, 6, "Screen or print border")
        ui.CTkLabel(card, text="Face sharpness", text_color=INK,
                    font=("Segoe UI", 15, "bold")).grid(row=8, sticky="w", padx=18, pady=(14, 0))
        self.quality = ui.CTkLabel(card, text="—", text_color=MUTED, font=("Segoe UI", 14))
        self.quality.grid(row=9, sticky="w", padx=18)
        self.controls, self.card = controls, card
        self.registration = ui.CTkFrame(self, width=300, fg_color="white", corner_radius=20)
        self.registration.pack_propagate(False)
        self.counter = ui.CTkLabel(self.registration, text="", font=("Segoe UI", 20, "bold"))
        self.counter.pack(pady=(22, 10))
        self.name = ui.CTkEntry(self.registration, placeholder_text="Your name", height=40)
        self.name.pack(fill="x", padx=20)
        self.instruction = ui.CTkLabel(self.registration, text="", wraplength=250, height=94,
                                       font=("Segoe UI", 16), justify="left")
        self.instruction.pack(padx=18)
        self.progress = ui.CTkProgressBar(self.registration)
        self.progress.pack(fill="x", padx=20, pady=10)
        self.record = ui.CTkButton(self.registration, text="Start capture", command=self.start_capture, height=40)
        self.record.pack(fill="x", padx=20, pady=6)
        self.back = ui.CTkButton(self.registration, text="Cancel", command=self.cancel, height=40)
        self.back.pack(fill="x", padx=20, pady=6)
        self.reports = ui.CTkTextbox(self, font=("Segoe UI", 16), wrap="word", corner_radius=16)
        self.import_reports = ui.CTkButton(self, text="Select and compare JSON reports",
                                           height=40, command=self.compare)
        self.reports.insert("end", "Select saved JSON files to compare trials.")
        self.reports.configure(state="disabled")
        self.bind("<Escape>", self.escape)
        self.bind("<space>", self.space)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.switch("Trial" if self.ready() else "Enrollment")

    def escape(self, event):
        if self.recording:
            self.cancel()
        elif self.trial is not None:
            self.stop()

    def ready(self):
        try:
            load_profile(PROFILE)
            return True
        except (sqlite3.Error, ValueError):
            return False

    def switch(self, mode):
        if self.recording:
            self.cancel()
        self.stop("Select a source and scenario.")
        self.tabs.set(mode)
        for item in (self.controls, self.card, self.registration, self.reports, self.import_reports):
            item.grid_remove()
        self.clock.configure(text="HybridVision")
        self.preview.grid()
        if mode == "Enrollment":
            self.registration.grid(row=1, column=1, rowspan=2, sticky="ns", padx=(0,24), pady=(0,24))
            self.refresh()
        elif mode == "Trial":
            self.controls.grid()
            self.card.grid()
            if not self.ready():
                self.screen.configure(text="Complete two sessions in Enrollment.")
        else:
            self.preview.grid_remove()
            self.reports.grid(row=1, columnspan=2, sticky="nsew", padx=24)
            self.import_reports.grid(row=2, columnspan=2, pady=20)

    def compare(self):
        paths = filedialog.askopenfilenames(filetypes=[("JSON", "*.json")])
        if not paths:
            return
        lines = []
        for i, path in enumerate(paths, 1):
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                if data["schema"] != 7:
                    raise ValueError
                counts = data["passive_frames"]
                first = data["first_match_s"]
                delay = "none" if first is None else f"{first:.2f} s"
                lines.append(f"{i}. {data['scenario']} · {data['source']} · {data['duration_s']} s\n"
                             f"Matched frames {data['matched_frames']}/{data['total_frames']}   ·   First match {delay}\n"
                             f"Likely live {counts['likely_live']}   ·   Suspect {counts['suspect']}   ·   "
                             f"Uncertain {counts['uncertain']}   ·   Border {data['border_frames']} frames")
            except (OSError, KeyError, ValueError, TypeError):
                lines.append(f"{i}. Unable to read a HybridVision report.")
        self.reports.configure(state="normal")
        self.reports.delete("1.0", "end")
        self.reports.insert("end", "\n\n".join(lines))
        self.reports.configure(state="disabled")

    def refresh(self):
        count, owner = self.db.execute("SELECT count(*), min(person) FROM sessions").fetchone()
        self.counter.configure(text=f"{count} sessions completed")
        if owner:
            self.name.configure(state="normal")
            self.name.delete(0, "end")
            self.name.insert(0, owner)
            self.name.configure(state="disabled")
        self.progress.set(0)
        self.screen.configure(text="Enrollment · Five poses", image="")
        self.record.configure(text="Add session" if count else "Start capture", state="normal", command=self.start_capture)
        self.back.configure(text="Go to trial", command=lambda: self.switch("Trial"),
                            state="normal" if self.ready() else "disabled")
        if count >= 2 and not self.ready():
            self.record.configure(text="Update profile", command=self.finish_profile)
            self.instruction.configure(text="Update the profile to include recent sessions.")
        else:
            self.instruction.configure(text="Profile ready. Add a session or start a trial." if count >= 2
                                       else "Change the lighting or distance for the second session." if count
                                       else "Enter your name. Your profile will be ready after two sessions.")

    def start_capture(self):
        self.owner = self.name.get().strip()
        if not self.owner:
            self.instruction.configure(text="Enter your name first.")
            return
        try:
            self.engines = self.engines or face_model.models()
            self.camera = cv2.VideoCapture(0)
            self.recording = True
            self.samples = []
            self.center = self.pending = None
            self.name.configure(state="disabled")
            self.record.configure(text="Save pose", command=self.capture, state="disabled")
            self.back.configure(text="Cancel session", command=self.cancel, state="normal")
            self.capture_tick()
        except (OSError, cv2.error):
            self.cancel()
            self.instruction.configure(text="Camera or model unavailable. Check setup.")

    def capture_tick(self):
        self.timer = self.pending = None
        try:
            ok, frame = self.camera.read()
            if not ok:
                self.cancel()
                self.instruction.configure(text="Check camera permissions.")
                return
            detector, recognizer = self.engines
            h, w = frame.shape[:2]
            detector.setInputSize((w,h))
            _, faces = detector.detect(frame)
            step = len(self.samples)
            hint = "One person at a time."
            if faces is not None and len(faces) == 1:
                face = faces[0]
                x,y,fw,fh = map(int, face[:4])
                hint = "Move closer and center your face."
                if min(fw,fh) >= 90 and min(x,y) >= 0 and x+fw <= w and y+fh <= h:
                    pose = face_model.pose(face)
                    hint = "Turn your head slowly."
                    if face_model.in_position(step, pose, self.center):
                        self.pending = (face_model.feature(recognizer,frame,face), pose)
                        hint = "Ready. Press Space to save."
                cv2.rectangle(frame,(x,y),(x+fw,y+fh),(255,182,95),2)
            self.instruction.configure(text=f"{step+1}/5 · {POSES[step]}\n{hint}")
            self.record.configure(state="normal" if self.pending else "disabled")
            self.render(frame)
            self.timer = self.after(25,self.capture_tick)
        except cv2.error:
            self.cancel()
            self.instruction.configure(text="Frame error. Restart capture.")

    def space(self, event):
        if self.recording:
            self.capture()
            return "break"

    def capture(self):
        if not self.recording or self.pending is None:
            return
        vector, pose = self.pending
        self.pending = None
        if not self.samples:
            self.center = pose
        self.samples.append(vector.tobytes())
        self.progress.set(len(self.samples)/5)
        if len(self.samples) == 5:
            try:
                profiles.add_session(self.db, self.owner, self.samples)
            except (ValueError, sqlite3.Error) as error:
                self.cancel()
                self.instruction.configure(text=str(error))
                return
            self.cancel()
            if self.db.execute("SELECT count(*) FROM sessions").fetchone()[0] >= 2:
                self.finish_profile()

    def finish_profile(self):
        try:
            profiles.fit(self.db)
        except (ValueError,sqlite3.Error) as error:
            self.refresh()
            self.instruction.configure(text=str(error))
            return
        self.switch("Trial")
        self.note.configure(text="Profile ready. Start a trial.")

    def cancel(self):
        self.recording = False
        self.samples = []
        self.pending = None
        self.stop()
        self.name.configure(state="normal")
        self.refresh()

    @staticmethod
    def add_result(card, row, title):
        ui.CTkLabel(card, text=title, text_color=INK, font=("Segoe UI", 17, "bold")).grid(
            row=row, sticky="w", padx=18, pady=(11, 1)
        )
        label = ui.CTkLabel(card, text="", text_color=MUTED, font=("Segoe UI", 15),
                            height=46, wraplength=264, justify="left", anchor="nw")
        label.grid(row=row+1, sticky="ew", padx=18)
        return label

    def source_changed(self, source):
        video = source == "Video"
        self.choose.configure(state="normal" if video else "disabled")
        hint = "Choose a video file." if video else "Select a scenario and start the trial."
        self.note.configure(text=Path(self.video_path).name if video and self.video_path else hint)

    def choose_video(self):
        path = filedialog.askopenfilename(
            title="Select a test video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v")]
        )
        if path:
            self.video_path = path
            self.source_changed("Video")
        return bool(path)

    def stop(self, message="Trial ended."):
        if self.timer is not None:
            self.after_cancel(self.timer)
        if self.camera is not None:
            self.camera.release()
        self.camera = self.timer = self.last_frame = None
        self.challenge.reset()
        self.scores.reset()
        self.show_results("—")
        if self.trial is not None:
            if self.frame_count:
                self.finished = self.trial
            self.trial = None
        summary = "Choose a source"
        if self.finished:
            summary = f"Last trial · {self.finished.scenario} · {self.finished.source}\n\n{self.finished.summary()}"
        self.screen.configure(image="", text=summary,
                              wraplength=max(270, self.screen.winfo_width() - 30),
                              font=("Segoe UI", 14), justify="left")
        self.screen.photo = None
        self.source.configure(state="normal")
        self.scenario.configure(state="normal")
        self.source_changed(self.source.get())
        self.save.configure(state="normal" if self.finished else "disabled")
        self.action.configure(text="Start trial")
        self.note.configure(text=message)

    def export(self):
        if not self.finished:
            return
        path = filedialog.asksaveasfilename(title="Anonymous trial report", initialfile=f"trial-{self.finished.scenario}-{int(monotonic()*1000)}.json",
                                            defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            try:
                self.finished.export(Path(path))
                self.note.configure(text="Anonymous report saved.")
            except OSError as error:
                messagebox.showerror("Could not save file", str(error), parent=self)

    def toggle(self):
        if self.camera is not None:
            self.stop()
            return
        self.video = self.source.get() == "Video"
        if self.video and not self.video_path and not self.choose_video():
            return
        try:
            self.owner, self.centers = load_profile(PROFILE)
        except (sqlite3.Error, ValueError):
            self.switch("Enrollment")
            return
        try:
            self.engines = self.engines or face_model.models()
            self.live_model = self.live_model or Liveness()
            self.camera = cv2.VideoCapture(self.video_path if self.video else 0)
            if not self.camera.isOpened():
                self.stop("Could not open file." if self.video else "Check the camera and Windows permissions.")
                return
            fps = self.camera.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 25.0
            self.frame_count = 0
            self.seconds = 0.0
            self.started = monotonic()
            self.source.configure(state="disabled")
            self.scenario.configure(state="disabled")
            self.choose.configure(state="disabled")
            self.save.configure(state="disabled")
            self.trial = Trial(self.scenario.get(), self.source.get())
            self.action.configure(text="End trial")
            self.note.configure(text="Video records challenge requests. Responses require a live camera."
                                if self.video else "The summary will appear here when the trial ends.")
            self.tick()
        except (cv2.error, OSError):
            self.stop("Could not open the source or load face models.")

    def show_results(self, v3, v2="—", quality="—", live=None, boundary="—"):
        if live is None:
            self.live_decision.reset()
            self.boundary_history.reset()
        self.boundary_status.configure(text=boundary)
        self.live_status.configure(text=live or "Waiting for a clear match.")
        self.match_status.configure(text=v3)
        self.motion_status.configure(text=v2)
        self.quality.configure(text=quality)

    def analyze(self, frame, now):
        self.observation = (False, "unavailable", False, False, False)
        if self.last_frame is not None and now - self.last_frame > 1:
            self.scores.reset()
            self.challenge.reset()
            self.live_decision.reset()
            self.boundary_history.reset()
        self.last_frame = now
        self.boundary = None
        detector, recognizer = self.engines
        height, width = frame.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(frame)
        if faces is None or len(faces) != 1:
            self.challenge.reset()
            self.scores.reset()
            message = "Center your face." if faces is None or not len(faces) else "One person at a time."
            self.show_results(message, message)
            return None

        face = faces[0]
        box = tuple(int(value) for value in face[:4])
        x, y, w, h = box
        if min(w, h) < 90 or x < 0 or y < 0 or x+w > width or y+h > height:
            self.challenge.reset()
            self.scores.reset()
            message = "Move closer and keep your face in view."
            self.show_results(message, message)
            return box

        quality = sharpness(frame, box)
        vector = face_model.feature(recognizer, frame, face)
        score = float((self.centers @ vector).max())
        if quality < BLUR_LIMIT:
            self.challenge.reset()
            self.scores.reset_v3()
            self.show_results("Blurry image. Hold still.", "Waiting", f"{quality:.0f} · Blurry")
            return box

        median, match = self.scores.v3(score, vector, box)
        if median is None:
            v3 = f"Collecting clear frames · {len(self.scores.history)}/{WINDOW}"
        else:
            result = f"Face matched · {self.owner}" if match else "No match"
            v3 = f"{result}\nMedian similarity {median:.2f}"
        if not match:
            self.challenge.reset()
            self.show_results(v3, "Waiting for a match.", f"{quality:.0f} · Clear")
            return box

        self.boundary = screen_boundary(frame, box)
        persistent = self.boundary_history.update(self.boundary, now)
        boundary_text = "Possible border" if persistent else (
            "Checking possible border" if self.boundary is not None else "No clear border"
        )
        try:
            state, live_median = self.live_decision.update(self.live_model.score(frame, box))
            live = {
                "loading": "Checking liveness…",
                "likely_live": "Likely live",
                "uncertain": "Uncertain",
                "suspect": "Possible presentation attack",
            }[state]
            if live_median is not None:
                live += f"\nModel score {live_median:.2f}"
        except (cv2.error, ValueError):
            self.live_decision.reset()
            state = "unavailable"
            live = "Liveness unavailable."

        requested = persistent or state in ("uncertain", "unavailable") or self.challenge.started is not None
        if state == "suspect":
            requested = False
            self.challenge.reset()
            movement = "Possible presentation attack · manual review."
        elif requested and self.video:
            movement = "Challenge requested · video"
        elif requested:
            movement = self.challenge.update(float(face_model.pose(face)[0]), now)
        elif state == "likely_live" and self.boundary is None:
            movement = "No challenge requested."
        else:
            movement = "Analyzing image…"
        completed = bool(self.challenge.sequence) and self.challenge.index == len(self.challenge.sequence)
        self.observation = (True, state, persistent, requested, completed)
        self.show_results(v3, movement, f"{quality:.0f} · Clear", live, boundary_text)
        return box

    def tick(self):
        self.timer = None
        try:
            ok, frame = self.camera.read()
            if not ok:
                if self.video:
                    self.stop("End of video." if self.frame_count else "Could not read video.")
                else:
                    self.stop("Camera disconnected. Check connection and permissions.")
                return
            if self.video:
                timestamp = self.camera.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if self.frame_count == 0:
                    self.origin = timestamp if math.isfinite(timestamp) else 0
                timestamp -= self.origin
                if self.frame_count and (not math.isfinite(timestamp) or timestamp <= self.seconds):
                    timestamp = self.seconds + 1 / self.fps
                self.seconds = max(0.0, timestamp)
            else:
                self.seconds = monotonic() - self.started
            box = self.analyze(frame, self.seconds)
            self.trial.observe(self.seconds, *self.observation)
            self.frame_count += 1
            self.clock.configure(text=f"{self.seconds:.1f} s   ·   {self.frame_count} frames")
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 182, 95), 2)
            if self.boundary is not None:
                cv2.polylines(frame, [self.boundary], True, (40, 174, 255), 2)
            self.render(frame)
            self.timer = self.after(1 if self.video else 25, self.tick)
        except cv2.error:
            self.stop("Frame error. Trial stopped.")

    def render(self, frame):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((max(1, self.screen.winfo_width()), max(1, self.screen.winfo_height())))
        self.screen.photo = ImageTk.PhotoImage(image)
        self.screen.configure(image=self.screen.photo, text="")

    def close(self):
        self.stop()
        self.db.close()
        self.destroy()


if __name__ == "__main__":
    ui.set_appearance_mode("light")
    Panel().mainloop()
