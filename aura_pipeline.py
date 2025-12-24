"""
AURA Pipeline Module
Importable functions for Streamlit and other applications
"""

import os
import torch
import whisper
import numpy as np
from pathlib import Path
import json
import re
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from transformers import pipeline as hf_pipeline
import librosa
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

import nltk
from nltk.tokenize import sent_tokenize
import spacy

# Configuration
CONFIG = {
    'BASE_DIR': Path('./'),
    'DATA_DIR': Path('./data'),
    'RAW_DATA_DIR': Path('./data/raw'),
    'PROCESSED_DATA_DIR': Path('./data/processed'),
    'MODEL_DIR': Path('./models'),
    'OUTPUT_DIR': Path('./outputs'),
    'WHISPER_MODEL': 'base',
    'SAMPLE_RATE': 16000,
    'MIN_SPEAKERS': 2,
    'MAX_SPEAKERS': 10,
    'AUTO_DETECT_SPEAKERS': True,
    'SUMMARIZER_CHECKPOINT': Path('./models/bart-large-cnn'),
    'SUMMARIZER_MODEL_DIR': Path('./models/bart-samsum-summarizer'),
    'MAX_INPUT_LENGTH': 1024,
    'MAX_SUMMARY_LENGTH': 150,
    'MIN_SUMMARY_LENGTH': 30,
}

# Initialize spaCy
try:
    nlp = spacy.load('en_core_web_sm')
except:
    nlp = None

# Ensure NLTK data
for resource in ['punkt', 'punkt_tab']:
    try:
        nltk.data.find(f'tokenizers/{resource}')
    except:
        nltk.download(resource, quiet=True)


def preprocess_audio(audio_path: Path, target_sr: int = CONFIG['SAMPLE_RATE']) -> Tuple:
    """Preprocess audio file"""
    try:
        audio, sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
        audio = librosa.util.normalize(audio)
        audio = librosa.effects.preemphasis(audio)
        
        output_path = audio_path.parent / f"{audio_path.stem}_processed.wav"
        sf.write(output_path, audio, target_sr)
        
        return output_path, audio, sr
    except Exception as e:
        print(f"Preprocessing error: {e}")
        return None, None, None


def detect_optimal_speakers(embeddings: np.ndarray, 
                           min_speakers: int = CONFIG['MIN_SPEAKERS'],
                           max_speakers: int = CONFIG['MAX_SPEAKERS']) -> int:
    """Auto-detect optimal number of speakers"""
    best_score = -1
    best_n = min_speakers
    
    for n in range(min_speakers, min(max_speakers + 1, len(embeddings))):
        clustering = AgglomerativeClustering(n_clusters=n)
        labels = clustering.fit_predict(embeddings)
        
        if len(set(labels)) > 1:
            score = silhouette_score(embeddings, labels)
            if score > best_score:
                best_score = score
                best_n = n
    
    return best_n


def speaker_diarization(audio_path: Path, 
                       num_speakers: Optional[int] = None,
                       auto_detect: bool = CONFIG['AUTO_DETECT_SPEAKERS']) -> List[Dict]:
    """Speaker diarization with dynamic detection"""
    try:
        wav = preprocess_wav(str(audio_path))
        encoder = VoiceEncoder("cpu")
        
        sampling_rate = CONFIG['SAMPLE_RATE']
        sec_per_segment = 1.5
        sec_per_overlap = 0.75
        
        segment_duration = int(sec_per_segment * sampling_rate)
        overlap_duration = int(sec_per_overlap * sampling_rate)
        step = segment_duration - overlap_duration
        
        segments = []
        for i in range(0, len(wav) - segment_duration + 1, step):
            segments.append(wav[i:i + segment_duration])
        
        if not segments:
            return []
        
        embeddings = np.array([encoder.embed_utterance(seg) for seg in segments])
        
        if auto_detect and num_speakers is None:
            num_speakers = detect_optimal_speakers(embeddings)
        elif num_speakers is None:
            num_speakers = CONFIG['MIN_SPEAKERS']
        
        clustering = AgglomerativeClustering(n_clusters=num_speakers)
        labels = clustering.fit_predict(embeddings)
        
        diarization_segments = []
        for i, label in enumerate(labels):
            start = i * (sec_per_segment - sec_per_overlap)
            end = start + sec_per_segment
            
            diarization_segments.append({
                'start': start,
                'end': end,
                'speaker': f'SPEAKER_{label:02d}'
            })
        
        # Merge consecutive segments
        merged = []
        if diarization_segments:
            current = diarization_segments[0]
            for seg in diarization_segments[1:]:
                if seg['speaker'] == current['speaker']:
                    current['end'] = seg['end']
                else:
                    merged.append(current)
                    current = seg
            merged.append(current)
        
        return merged
        
    except Exception as e:
        print(f"Diarization error: {e}")
        return []


def transcribe_audio(audio_path: Path, 
                    model_name: str = CONFIG['WHISPER_MODEL']) -> Dict:
    """Transcribe audio using Whisper"""
    try:
        model = whisper.load_model(model_name)
        
        result = model.transcribe(
            str(audio_path),
            language='en',
            task='transcribe',
            verbose=False,
            word_timestamps=True
        )
        
        return result
    except Exception as e:
        print(f"Transcription error: {e}")
        return None


def align_speakers_with_transcript(diarization: List[Dict], 
                                   whisper_result: Dict) -> List[Dict]:
    """Align speaker labels with transcript"""
    if not diarization or not whisper_result:
        return whisper_result.get('segments', []) if whisper_result else []
    
    transcript_segments = whisper_result['segments']
    aligned = []
    
    for segment in transcript_segments:
        seg_start = segment['start']
        seg_end = segment['end']
        text = segment['text'].strip()
        
        speaker = 'Unknown'
        max_overlap = 0
        
        for diar_seg in diarization:
            overlap_start = max(seg_start, diar_seg['start'])
            overlap_end = min(seg_end, diar_seg['end'])
            overlap = max(0, overlap_end - overlap_start)
            
            if overlap > max_overlap:
                max_overlap = overlap
                speaker = diar_seg['speaker']
        
        aligned.append({
            'start': seg_start,
            'end': seg_end,
            'speaker': speaker,
            'text': text
        })
    
    return aligned


def extract_action_items(text: str, aligned_transcript: List[Dict] = None) -> List[Dict]:
    """Extract action items using NLP"""
    action_items = []
    
    action_patterns = [
        r"\b(?:will|should|need to|must|have to)\s+(?:be\s+)?(?:done|completed|finished|reviewed|sent|prepared|updated|created|developed|submit|deliver|implement)",
        r"\baction\s+item[s]?[\:\-]",
        r"\bto[\-\s]?do[\:\-]",
        r"\btask[s]?[\:\-]",
        r"\bassignment[s]?[\:\-]",
        r"\bdeadline[\:\-]",
        r"\bby\s+(?:end\s+of\s+)?(?:monday|tuesday|wednesday|thursday|friday|next\s+week|tomorrow|EOD|today)",
        r"\bdue\s+(?:on|by)",
        r"\b(?:I|we|you|they|he|she)\s+(?:will|'ll|shall)\s+\w+",
        r"\blet'?s\s+(?:make\s+sure|ensure|get|have)",
        r"\bneed[s]?\s+to\s+(?:follow\s+up|complete|finish|send|prepare|review)",
    ]
    
    exclude_patterns = [
        r"^(?:okay|ok|right|well|so|um|uh|yeah|yes|no|maybe|actually|basically)",
        r"^(?:I|we|you)\s+(?:think|believe|feel|guess|suppose|mean|know)",
    ]
    
    try:
        sentences = sent_tokenize(text)
    except:
        sentences = [s.strip() for s in text.split('.') if s.strip()]
    
    for sentence in sentences:
        if len(sentence.split()) < 5:
            continue
        
        sentence_lower = sentence.lower().strip()
        
        should_exclude = any(re.match(pat, sentence_lower) for pat in exclude_patterns)
        if should_exclude:
            continue
        
        is_action = any(re.search(pat, sentence_lower) for pat in action_patterns)
        
        if is_action:
            assignee = 'Unassigned'
            if nlp:
                try:
                    doc = nlp(sentence)
                    for ent in doc.ents:
                        if ent.label_ == 'PERSON':
                            assignee = ent.text
                            break
                except:
                    pass
            
            deadline = 'Not specified'
            deadline_patterns = [
                r"by\s+((?:end\s+of\s+)?(?:next\s+)?(?:monday|tuesday|wednesday|thursday|friday|this\s+week|next\s+week|tomorrow|today|EOD))",
                r"due\s+(?:on|by)\s+(\w+(?:\s+\d{1,2})?)",
                r"deadline[\:\s]+(\w+(?:\s+\d{1,2})?)",
                r"(\d{1,2}/\d{1,2}(?:/\d{2,4})?)",
            ]
            
            for pattern in deadline_patterns:
                match = re.search(pattern, sentence_lower)
                if match:
                    deadline = match.group(1).title()
                    break
            
            priority = 'Medium'
            if any(word in sentence_lower for word in ['urgent', 'asap', 'immediately', 'critical']):
                priority = 'High'
            elif any(word in sentence_lower for word in ['low priority', 'when possible']):
                priority = 'Low'
            
            task_text = re.sub(r'^(?:And|But|So|Also|Then|Now|Well|Okay|Ok|Right),?\s+', '', sentence.strip())
            
            action_items.append({
                'task': task_text,
                'assignee': assignee,
                'deadline': deadline,
                'status': 'Pending',
                'priority': priority
            })
    
    return action_items


def load_summarization_model(model_path: Path = None):
    """Load summarization model"""
    if model_path is None:
        model_path = CONFIG['SUMMARIZER_MODEL_DIR']
    
    if (model_path / "pytorch_model.bin").exists() or (model_path / "model.safetensors").exists():
        try:
            return hf_pipeline("summarization", model=str(model_path), tokenizer=str(model_path), device=-1)
        except:
            pass
    
    try:
        return hf_pipeline("summarization", model=str(CONFIG['SUMMARIZER_CHECKPOINT']), 
                          tokenizer=str(CONFIG['SUMMARIZER_CHECKPOINT']), device=-1)
    except Exception as e:
        print(f"Model loading error: {e}")
        return None


def generate_summary(transcript: str, summarizer=None) -> str:
    """Generate meeting summary"""
    if summarizer is None:
        summarizer = load_summarization_model()
    
    if summarizer is None:
        return "Summary generation unavailable"
    
    try:
        words = transcript.split()
        if len(words) > 900:
            transcript = ' '.join(words[:900])
        
        result = summarizer(
            transcript,
            max_length=CONFIG['MAX_SUMMARY_LENGTH'],
            min_length=CONFIG['MIN_SUMMARY_LENGTH'],
            do_sample=False,
            truncation=True
        )
        
        return result[0]['summary_text']
    except Exception as e:
        return f"Summary generation failed: {str(e)}"


def process_meeting(audio_path: Path, 
                   meeting_id: str = None,
                   num_speakers: int = None) -> Dict:
    """Complete meeting processing pipeline"""
    if meeting_id is None:
        meeting_id = audio_path.stem
    
    if not audio_path.exists():
        return None
    
    # Create output directory if needed
    CONFIG['PROCESSED_DATA_DIR'].mkdir(parents=True, exist_ok=True)
    
    # Process
    processed_audio, _, _ = preprocess_audio(audio_path)
    if not processed_audio:
        return None
    
    diarization = speaker_diarization(processed_audio, num_speakers)
    whisper_result = transcribe_audio(processed_audio)
    
    if not whisper_result:
        return None
    
    aligned_transcript = align_speakers_with_transcript(diarization, whisper_result)
    transcript_text = whisper_result['text']
    action_items = extract_action_items(transcript_text, aligned_transcript)
    summary = generate_summary(transcript_text)
    
    result = {
        'meeting_id': meeting_id,
        'audio_path': str(audio_path),
        'duration_seconds': whisper_result.get('segments', [{}])[-1].get('end', 0),
        'num_speakers': len(set(s['speaker'] for s in diarization)) if diarization else 0,
        'full_transcript': transcript_text,
        'aligned_transcript': aligned_transcript,
        'summary': summary,
        'action_items': action_items,
        'metadata': {
            'whisper_model': CONFIG['WHISPER_MODEL'],
            'speaker_detection': 'auto' if CONFIG['AUTO_DETECT_SPEAKERS'] else 'fixed'
        }
    }
    
    output_path = CONFIG['PROCESSED_DATA_DIR'] / f"{meeting_id}_processed.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    return result


def generate_meeting_report(result: Dict) -> str:
    """Generate formatted text report"""
    lines = []
    
    lines.append("=" * 60)
    lines.append(f"MEETING REPORT: {result['meeting_id']}")
    lines.append("=" * 60)
    lines.append("")
    
    lines.append("📊 OVERVIEW")
    lines.append("-" * 60)
    lines.append(f"Duration: {result['duration_seconds']:.1f} seconds")
    lines.append(f"Speakers: {result['num_speakers']}")
    lines.append(f"Action Items: {len(result['action_items'])}")
    lines.append("")
    
    lines.append("📄 SUMMARY")
    lines.append("-" * 60)
    lines.append(result['summary'])
    lines.append("")
    
    lines.append("✅ ACTION ITEMS")
    lines.append("-" * 60)
    if result['action_items']:
        for idx, item in enumerate(result['action_items'], 1):
            lines.append(f"\n[{idx}] {item['task']}")
            lines.append(f"    👤 Assignee: {item['assignee']}")
            lines.append(f"    📅 Deadline: {item['deadline']}")
            lines.append(f"    🎯 Priority: {item['priority']}")
    else:
        lines.append("(No action items extracted)")
    lines.append("")
    
    lines.append("💬 TRANSCRIPT SAMPLE")
    lines.append("-" * 60)
    for segment in result['aligned_transcript'][:10]:
        timestamp = f"[{int(segment['start']//60):02d}:{int(segment['start']%60):02d}]"
        lines.append(f"{timestamp} {segment['speaker']}: {segment['text']}")
    
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


def calculate_statistics(results: List[Dict]) -> Dict:
    """Calculate statistics across meetings"""
    if not results:
        return {}
    
    stats = {
        'total_meetings': len(results),
        'total_duration': sum(r['duration_seconds'] for r in results),
        'avg_speakers': np.mean([r['num_speakers'] for r in results]),
        'total_action_items': sum(len(r['action_items']) for r in results),
        'avg_action_items': np.mean([len(r['action_items']) for r in results]),
        'meetings_by_speaker_count': {},
        'action_items_by_priority': {'High': 0, 'Medium': 0, 'Low': 0}
    }
    
    for result in results:
        n = result['num_speakers']
        stats['meetings_by_speaker_count'][n] = stats['meetings_by_speaker_count'].get(n, 0) + 1
        
        for item in result['action_items']:
            priority = item.get('priority', 'Medium')
            stats['action_items_by_priority'][priority] += 1
    
    return stats