# alert_manager.py
import time
from playsound import playsound
import threading
import json
from datetime import datetime
import os
import tkinter as tk
from tkinter import messagebox

LOGFILE = "events.log"

class AlertManager:
    def __init__(self):
        # Define alert states
        self.STATE_NORMAL = 0
        self.STATE_ATTENTION = 1
        self.STATE_WARNING = 2
        self.STATE_DANGER = 3

        self.state = self.STATE_NORMAL
        
        # Instant alerts - no delay
        self.hysteresis_durations = {
            self.STATE_NORMAL: 0,
            self.STATE_ATTENTION: 0,
            self.STATE_WARNING: 0,
            self.STATE_DANGER: 0
        }

        self.state_start_time = time.time()
        self.current_risk_level = self.STATE_NORMAL

        # Define sound files - ONLY for WARNING and DANGER
        self.audio_dir = "audio"
        self.sounds = {
            self.STATE_WARNING: os.path.join(self.audio_dir, "chime_loud.mp3"),
            self.STATE_DANGER: os.path.join(self.audio_dir, "alert_siren.mp3")
        }

        # Check if audio files exist
        for state_level in [self.STATE_WARNING, self.STATE_DANGER]:
            if not os.path.exists(self.sounds.get(state_level, "")):
                print(f"Warning: Audio file not found for state {state_level}: {self.sounds.get(state_level, 'N/A')}")

        # Track if popup is already shown to avoid multiple popups
        self.popup_shown = False
        
        # Initialize tkinter root (hidden)
        self.root = None

    def _log(self, event):
        try:
            with open(LOGFILE, "a") as f:
                f.write(f"{datetime.now().isoformat()} - {event}\n")
        except IOError:
            print(f"Warning: Could not write to log file {LOGFILE}")

    def _play_sound_nonblocking(self, state):
        filename = self.sounds.get(state)
        if filename and os.path.exists(filename):
            try:
                t = threading.Thread(target=playsound, args=(filename,), daemon=True)
                t.start()
            except Exception as e:
                print(f"Error playing sound {filename}: {e}")

    def _show_popup(self):
        """Show a popup message for ATTENTION state"""
        def popup_thread():
            try:
                # Create root window if it doesn't exist
                if self.root is None:
                    self.root = tk.Tk()
                    self.root.withdraw()  # Hide the main window
                
                # Show message box
                messagebox.showwarning(
                    "Drowsiness Alert", 
                    "Please take a rest!\n\nYou're showing signs of drowsiness."
                )
                self.popup_shown = False  # Reset flag after popup is closed
            except Exception as e:
                print(f"Error showing popup: {e}")
                self.popup_shown = False
        
        if not self.popup_shown:
            self.popup_shown = True
            t = threading.Thread(target=popup_thread, daemon=True)
            t.start()

    def check_and_trigger(self, risk_score):
        # ADJUSTED THRESHOLDS - More realistic progression
        new_risk_level = self.STATE_NORMAL
        if risk_score >= 70:  # Eyes closed 5+ seconds - DANGER
            new_risk_level = self.STATE_DANGER
        elif risk_score >= 50:  # Eyes closing often - WARNING
            new_risk_level = self.STATE_WARNING
        elif risk_score >= 30:  # Frequent blinking - ATTENTION
            new_risk_level = self.STATE_ATTENTION

        now = time.time()

        # If risk level changed, reset timer
        if new_risk_level != self.current_risk_level:
            self.state_start_time = now
            self.current_risk_level = new_risk_level

        # Check duration requirement
        duration_in_current_risk = now - self.state_start_time
        required_duration = self.hysteresis_durations.get(self.current_risk_level, 0)

        # Update state upwards if needed
        if duration_in_current_risk >= required_duration and self.state < self.current_risk_level:
            if self.state != self.current_risk_level:
                self.state = self.current_risk_level
                self._on_enter_state(self.state, risk_score)

        # Immediately drop state if risk decreases
        elif new_risk_level < self.state:
            if self.state != new_risk_level:
                old_state = self.state
                self.state = new_risk_level
                # Reset popup flag when returning to normal
                if self.state == self.STATE_NORMAL:
                    self.popup_shown = False
                self._on_enter_state(self.state, risk_score)
                self.current_risk_level = new_risk_level
                self.state_start_time = now

    def _on_enter_state(self, state, risk):
        """Actions when entering a new state"""
        self._log(f"State change: {state}, Risk: {risk}")
        
        # NORMAL state: No sound, no popup
        if state == self.STATE_NORMAL:
            pass
        
        # ATTENTION state: Show popup, NO sound
        elif state == self.STATE_ATTENTION:
            self._show_popup()
        
        # WARNING state: Play chime_loud.mp3
        elif state == self.STATE_WARNING:
            self._play_sound_nonblocking(state)
        
        # DANGER state: Play alert_siren.mp3 twice
        elif state == self.STATE_DANGER:
            self._play_sound_nonblocking(state)
            # Play danger sound twice for emphasis
            threading.Timer(1.0, lambda: self._play_sound_nonblocking(state)).start()