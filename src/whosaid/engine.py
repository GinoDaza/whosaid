"""Main VoiceEngine for speaker-attributed transcription."""

import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from .audio import SAMPLE_RATE, decode_audio, _voiced
from .models import download_sherpa_models

CONFIDENT_MARGIN = 0.05

class VoiceEngine:
    def __init__(self, data_dir: Union[str, Path, None] = None, whisper_model: str = "small"):
        """Initialize the VoiceEngine.
        
        Args:
            data_dir: Path to directory for storing models and enrolled profiles.
                      Defaults to ~/.whosaid
            whisper_model: Size of the faster-whisper model ('tiny', 'base', 'small', 'medium', 'large-v3').
        """
        self.data_dir = Path(data_dir) if data_dir else Path.home() / ".whosaid"
        self.whisper_model_name = whisper_model
        self.models_dir = self.data_dir / "models"
        self.profiles_dir = self.data_dir / "profiles"
        
        self.segmentation_model = self.models_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
        self.embedding_model = self.models_dir / "nemo_en_titanet_large.onnx"
        
        self._lock = threading.Lock()
        self._whisper = None
        self._diarizers = {}
        self._extractor = None

    def download_models(self):
        """Fetch the speaker models (~110MB) into the models dir if missing.
        Called automatically on first use; exposed for pre-downloading ahead of time.
        Whisper weights download themselves on first use.
        """
        download_sherpa_models(self.models_dir, self.segmentation_model, self.embedding_model)

    def _get_whisper(self):
        with self._lock:
            if self._whisper is None:
                from faster_whisper import WhisperModel
                self._whisper = WhisperModel(
                    self.whisper_model_name,
                    device="cpu",
                    compute_type="int8",
                    download_root=str(self.models_dir / "whisper"),
                )
        return self._whisper

    def _get_diarizer(self, num_speakers: int):
        self.download_models()
        with self._lock:
            if num_speakers not in self._diarizers:
                import sherpa_onnx
                config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                    segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                            model=str(self.segmentation_model)
                        ),
                    ),
                    embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                        model=str(self.embedding_model), num_threads=2
                    ),
                    clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers),
                    # fine thresholds: don't bridge quick speaker alternations
                    min_duration_on=0.2,
                    min_duration_off=0.1,
                )
                self._diarizers[num_speakers] = sherpa_onnx.OfflineSpeakerDiarization(config)
        return self._diarizers[num_speakers]

    def _get_extractor(self):
        self.download_models()
        with self._lock:
            if self._extractor is None:
                import sherpa_onnx
                config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self.embedding_model), num_threads=2
                )
                self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        return self._extractor

    def compute_embedding(self, audio: np.ndarray) -> Optional[np.ndarray]:
        extractor = self._get_extractor()
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=audio)
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        emb = np.array(extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else None

    def enroll_profile(self, name: str, audio_path: Union[str, Path], save_to_disk: bool = True) -> Dict:
        """Compute the voice profile embedding for speaker `name`.
        
        Args:
            name: The name/label for the speaker profile.
            audio_path: Path to the isolated audio clip of the speaker.
            save_to_disk: If True, saves the profile to the data directory so it can
                          be automatically picked up by load_profiles().
                          
        Returns:
            A dictionary containing the profile data including the embedding.
        """
        audio = _voiced(decode_audio(audio_path))
        duration = len(audio) / SAMPLE_RATE
        if duration < 5.0:
            raise ValueError(f"clip has only {duration:.1f}s of speech, need at least 5s")
        win = 5 * SAMPLE_RATE
        windows = [audio[i : i + win] for i in range(0, len(audio), win)]
        if len(windows[-1]) < win // 2:
            windows = windows[:-1] or windows
            
        embs = [e for w in windows if (e := self.compute_embedding(w)) is not None]
        if not embs:
            raise ValueError("could not extract a voice embedding from the clip")

        windows_list = [e.tolist() for e in embs]
        total = duration
        
        if save_to_disk:
            self.profiles_dir.mkdir(parents=True, exist_ok=True)
            profile_file = self.profiles_dir / f"{name}.json"
            if profile_file.is_file():
                old = json.loads(profile_file.read_text())
                if old.get("model") == self.embedding_model.name:
                    windows_list = old.get("windows", []) + windows_list
                    total += old.get("duration_sec", 0)
                    
            emb_mean = np.mean(np.array(windows_list, dtype=np.float32), axis=0)
            emb_mean /= np.linalg.norm(emb_mean)
            profile = {
                "name": name,
                "model": self.embedding_model.name,
                "duration_sec": round(total, 1),
                "embedding": emb_mean.tolist(),
                "windows": windows_list,
            }
            profile_file.write_text(json.dumps(profile))
            return profile
            
        emb_mean = np.mean(np.array(windows_list, dtype=np.float32), axis=0)
        emb_mean /= np.linalg.norm(emb_mean)
        return {
            "name": name,
            "model": self.embedding_model.name,
            "duration_sec": round(total, 1),
            "embedding": emb_mean.tolist(),
            "windows": windows_list,
        }

    def delete_profile(self, name: str) -> bool:
        """Delete an enrolled voice profile from disk.
        
        Args:
            name: The name of the speaker profile to delete.
            
        Returns:
            True if the profile was deleted, False if it didn't exist.
        """
        profile_file = self.profiles_dir / f"{name}.json"
        if profile_file.is_file():
            profile_file.unlink()
            return True
        return False

    def load_profiles(self) -> Dict[str, np.ndarray]:
        """Load enrolled profiles stored on disk in the profiles directory.
        
        Returns:
            Dictionary mapping speaker names to their embedding numpy arrays.
        """
        profiles = {}
        if self.profiles_dir.is_dir():
            for f in self.profiles_dir.glob("*.json"):
                data = json.loads(f.read_text())
                if data.get("model") == self.embedding_model.name:
                    profiles[data["name"]] = np.array(data["embedding"], dtype=np.float32)
        return profiles

    def _transcribe(self, audio: np.ndarray, log) -> List[Dict]:
        """Run whisper and return a flat list of words with timestamps."""
        duration = len(audio) / SAMPLE_RATE
        t0 = time.time()
        model = self._get_whisper()
        log(f"whisper model ready ({time.time() - t0:.1f}s)")
        t0 = time.time()

        segments, info = model.transcribe(
            audio,
            language=None,
            multilingual=True,
            word_timestamps=True,
            vad_filter=True,
        )
        log(f"detected language: {info.language} (p={info.language_probability:.2f})")

        words = []
        last_pct = -10
        for seg in segments:
            for w in seg.words or []:
                words.append({"start": w.start, "end": w.end, "text": w.word})
            pct = int(100 * seg.end / max(duration, 0.1))
            if pct >= last_pct + 10:
                log(f"transcribing... {min(pct, 100)}% ({seg.end:.0f}/{duration:.0f}s)")
                last_pct = pct
        log(f"transcription done: {len(words)} words in {time.time() - t0:.1f}s")
        return words

    def _diarize(self, audio: np.ndarray, profiles: Dict[str, np.ndarray], log) -> List[Dict]:
        """Segment audio into speaker turns labeled with profile names when enrolled."""
        t0 = time.time()
        num_speakers = max(2, len(profiles))
        sd = self._get_diarizer(num_speakers)
        log(f"diarizing ({num_speakers} speakers)...")
        result = sd.process(audio).sort_by_start_time()
        segments = [
            {"start": r.start, "end": r.end, "cluster": int(r.speaker)} for r in result
        ]
        log(f"diarization done: {len(segments)} segments in {time.time() - t0:.1f}s")
        if not segments:
            return []

        if len(profiles) >= 1:
            self._label_with_profiles(audio, segments, profiles, log)
        else:
            log("no voice profiles enrolled, using generic speaker labels")
            for s in segments:
                s["speaker"] = f"Speaker {s['cluster'] + 1}"
        return segments

    def _label_with_profiles(self, audio: np.ndarray, segments: List[Dict], profiles: Dict[str, np.ndarray], log):
        """Label each segment by voice similarity to the enrolled profiles."""
        names = list(profiles)
        for s in segments:
            chunk = audio[int(s["start"] * SAMPLE_RATE) : int(s["end"] * SAMPLE_RATE)]
            emb = self.compute_embedding(chunk) if len(chunk) > 0 else None
            if emb is None:
                s["sims"], s["margin"] = None, 0.0
            else:
                s["sims"] = {n: float(np.dot(emb, profiles[n])) for n in names}
                if len(names) >= 2:
                    top = sorted(s["sims"].values(), reverse=True)
                    s["margin"] = top[0] - top[1]
                else:
                    s["margin"] = s["sims"][names[0]]

        votes = {}
        for s in segments:
            if s["sims"]:
                is_confident = (len(names) >= 2 and s["margin"] >= CONFIDENT_MARGIN) or (len(names) == 1 and s["margin"] > 0.5)
                if is_confident:
                    best = max(names, key=s["sims"].get)
                    cluster_votes = votes.setdefault(s["cluster"], {n: 0.0 for n in names})
                    cluster_votes[best] += s["end"] - s["start"]

        direct = fallback = 0
        for s in segments:
            if s["sims"]:
                is_confident = (len(names) >= 2 and s["margin"] >= CONFIDENT_MARGIN) or (len(names) == 1 and s["margin"] > 0.5)
                if is_confident:
                    label = max(names, key=s["sims"].get)
                    direct += 1
                elif s["cluster"] in votes:
                    label = max(names, key=votes[s["cluster"]].get)
                    fallback += 1
                else:
                    label = max(names, key=s["sims"].get)
                    fallback += 1
            else:
                label = names[0] if names else "Unknown"
                fallback += 1
                
            s["speaker"] = label
            s.pop("sims", None)
            s.pop("margin", None)
            
        log(f"labeled {direct} segment(s) by voice match, {fallback} by cluster fallback")

    def _identify_gap_words(self, audio: np.ndarray, words: List[Dict], segments: List[Dict], profiles: Dict[str, np.ndarray], log) -> List[Dict]:
        """Words not covered by any diarization segment are grouped and identified by voice directly."""
        def covered(w):
            mid = (w["start"] + w["end"]) / 2
            return any(s["start"] <= mid <= s["end"] for s in segments)

        groups, current = [], []
        for w in words:
            if covered(w):
                if current:
                    groups.append(current)
                    current = []
            elif current and w["start"] - current[-1]["end"] > 0.8:
                groups.append(current)
                current = [w]
            else:
                current.append(w)
        if current:
            groups.append(current)

        added = 0
        names = list(profiles)
        for g in groups:
            start, end = g[0]["start"], g[-1]["end"]
            if end - start < 0.5:
                continue
            emb = self.compute_embedding(audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)])
            if emb is None:
                continue
                
            sims = {n: float(np.dot(emb, profiles[n])) for n in names}
            
            if len(names) >= 2:
                top = sorted(sims.values(), reverse=True)
                if top[0] - top[1] < CONFIDENT_MARGIN:
                    continue
            else:
                if sims[names[0]] <= 0.5:
                    continue

            segments.append(
                {
                    "start": start,
                    "end": end,
                    "cluster": -1,
                    "speaker": max(names, key=sims.get),
                }
            )
            added += 1
            
        if added:
            segments.sort(key=lambda s: s["start"])
            log(f"{added} uncovered snippet(s) identified by voice")
        return segments

    def _merge(self, words: List[Dict], segments: List[Dict]) -> List[Dict]:
        """Assign each word to the diarization segment with the closest overlap."""
        if not words:
            return []
        if not segments:
            return [
                {
                    "speaker": "Unknown",
                    "start": words[0]["start"],
                    "end": words[-1]["end"],
                    "text": "".join(w["text"] for w in words).strip(),
                }
            ]

        def speaker_at(t: float) -> str:
            best, best_dist = None, float("inf")
            for s in segments:
                if s["start"] <= t <= s["end"]:
                    return s["speaker"]
                dist = min(abs(t - s["start"]), abs(t - s["end"]))
                if dist < best_dist:
                    best, best_dist = s["speaker"], dist
            return best

        turns = []
        for w in words:
            mid = (w["start"] + w["end"]) / 2
            speaker = speaker_at(mid)
            if turns and turns[-1]["speaker"] == speaker:
                turns[-1]["end"] = w["end"]
                turns[-1]["text"] += w["text"]
            else:
                turns.append(
                    {"speaker": speaker, "start": w["start"], "end": w["end"], "text": w["text"]}
                )
        for t in turns:
            t["text"] = t["text"].strip()
            t["start"] = round(t["start"], 2)
            t["end"] = round(t["end"], 2)
        return turns

    def transcribe_file(self, audio_file: Union[str, Path], profiles: Optional[Dict[str, np.ndarray]] = None, log=lambda msg: None) -> Dict:
        """Full pipeline for one audio file (any format PyAV can decode).
        
        Args:
            audio_file: Path to the audio file.
            profiles: Dictionary of {name: numpy embedding}. If None, will load enrolled profiles from disk.
            log: Callback function for logging progress.
            
        Returns:
            A dictionary containing the duration, processing time, grouped turns, and formatted text.
        """
        audio_file = Path(audio_file)
        t0 = time.time()
        log(f"decoding {audio_file.name}")
        audio = decode_audio(audio_file)
        duration = len(audio) / SAMPLE_RATE
        log(f"audio duration: {duration:.1f}s")
        if duration < 1.0:
            raise ValueError("recording is shorter than 1 second")

        words = self._transcribe(audio, log)
        
        if profiles is None:
            profiles = self.load_profiles()
            
        segments = self._diarize(audio, profiles, log)
        if segments and len(profiles) >= 1:
            segments = self._identify_gap_words(audio, words, segments, profiles, log)
            
        turns = self._merge(words, segments)

        elapsed = time.time() - t0
        log(f"done in {elapsed:.1f}s (audio {duration:.1f}s, RTF {elapsed / duration:.2f})")
        return {
            "duration_sec": round(duration, 1),
            "processing_sec": round(elapsed, 1),
            "turns": turns,
            "text": "\n".join(f"[{t['speaker']}] {t['text']}" for t in turns),
        }
