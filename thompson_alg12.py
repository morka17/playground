import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta as beta_dist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Union, Tuple, Set
import pandas as pd
import warnings
from collections import defaultdict
import threading
import copy
import hashlib
import pickle
from pathlib import Path
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from functools import lru_cache
from pyignite import Client
from pyignite.datatypes import String, Float, BinaryObject

# Suppress warnings and setup logging
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Configuration constants
CONFIG = {
    'IGNITE_HOST': 'localhost',
    'IGNITE_PORT': 10800,
    'CACHE_PATH': 'cache/',
    'DATASETS_PATH': 'datasets/',
    'BATCH_SIZE': 50,
    'MAX_QUESTIONS_IN_MEMORY': 10000,
    'SIMILARITY_CACHE_SIZE': 1000,
    'THREAD_POOL_SIZE': 4,
    'PERFORMANCE_UPDATE_THRESHOLD': 10
}

# Ensure cache directory exists
Path(CONFIG['CACHE_PATH']).mkdir(exist_ok=True)

# Thread lock for dictionary operations
dict_lock = threading.Lock()

# ------------------------------------------------------------------------------
# Data Classes (Unchanged except for Student)
# ------------------------------------------------------------------------------

@dataclass
class QuestionData:
    question_id: str
    question: str
    question_type: str
    assessment: str
    subject: str
    topic: str
    subtopic: str
    difficulty: float
    options: Dict[str, Union[str, float]]
    correct: str
    question_hash: str = ""
    
    def __post_init__(self):
        if not self.question_hash:
            self.question_hash = self._compute_hash()
        
        self.difficulty = max(0.0, min(1.0, self.difficulty))
        self.subject = self.subject.lower().strip()
        self.topic = self.topic.lower().strip()
        self.subtopic = self.subtopic.lower().strip()
        self.assessment = self.assessment.upper().strip()

    def _compute_hash(self) -> str:
        content = f"{self.question}{self.subject}{self.topic}{self.difficulty}"
        return hashlib.md5(content.encode()).hexdigest()

    @classmethod
    def from_json(cls, raw: Dict[str, Union[str, float]]) -> "QuestionData":
        return cls(
            question_id=str(raw.get("id", f"Q_{random.randint(1, 1_000_000)}")),
            question=str(raw["question"]).strip(),
            question_type=str(raw.get("question_type", "multiple_choice")).strip(),
            assessment=str(raw.get("assessment", "SAT")).strip(),
            subject=str(raw.get("subject", "math")).strip(),
            topic=str(raw.get("topic", "general")).strip(),
            subtopic=str(raw.get("subtopic", raw.get("topic", "general"))).strip(),
            difficulty=float(raw.get("difficulty", 0.5)),
            options=raw.get("options", {}),
            correct=str(raw.get("correct", "A")).strip(),
        )

@dataclass
class AttemptRecord:
    id: str
    student_id: str
    question_id: str
    timestamp: datetime
    correct: bool
    time_taken: int
    difficulty: float
    subject: str
    topic: str
    subtopic: str
    confidence_level: int
    assessment: str
    room_id: Optional[str] = None
    batch_number: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass
class SubjectStats:
    id: str
    student_id: str
    subject: str
    assessment: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    average_time: float = 0.0
    mastery_level: float = 0.0
    current_streak: int = 0
    best_streak: int = 0
    trend: str = "stable"
    confidence_score: float = 0.0
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass
class TopicStats:
    id: str
    student_id: str
    subject: str
    topic: str
    assessment: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    average_time: float = 0.0
    consecutive_correct: int = 0
    consecutive_incorrect: int = 0
    mastery_level: float = 0.0
    priority_score: float = 0.0
    trend: str = "stable"
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass
class LearningRoom:
    id: str
    student_id: str
    name: str
    subject: str
    assessment: str
    topic: Optional[str] = None
    subtopic: Optional[str] = None
    focus_mode: str = "subject"
    questions_attempted: int = 0
    accuracy_rate: float = 0.0
    session_start: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_activity: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    active: bool = True

@dataclass
class Bandit:
    user_id: str
    bandit_key: str
    alpha: float = 1.0
    beta: float = 1.0
    history: List[Tuple[float, float]] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass
class Student:
    id: str
    performance_history: List[AttemptRecord] = field(default_factory=list)
    subject_stats: Dict[str, SubjectStats] = field(default_factory=dict)
    topic_stats: Dict[str, TopicStats] = field(default_factory=dict)
    subject_abilities: Dict[str, float] = field(default_factory=dict)
    active_rooms: List[LearningRoom] = field(default_factory=list)
    preferred_subjects: List[str] = field(default_factory=list)
    preferred_assessments: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

# ------------------------------------------------------------------------------
# Ignite-Based Database Manager
# ------------------------------------------------------------------------------

class DatabaseManager:
    """Apache Ignite-based database manager for questions, dictionaries for other data"""
    
    def __init__(self, host: str = CONFIG['IGNITE_HOST'], port: int = CONFIG['IGNITE_PORT']):
        self.client = Client()
        self.host = host
        self.port = port
        self.cache_name = 'questions'
        self.students = {}  # Dictionary for student data
        self.attempts = {}  # Dictionary for attempt records
        self.rooms = {}    # Dictionary for learning rooms
        self.cache = {}    # In-memory cache for questions
        self.cache_lock = threading.Lock()
        self._init_ignite()

    def _init_ignite(self):
        """Initialize Ignite cache and schema"""
        try:
            self.client.connect(self.host, self.port)
            # Create cache for questions if not exists
            cache_config = {
                'name': self.cache_name,
                'query_entities': [{
                    'table_name': 'questions',
                    'key_type': String,
                    'value_type': BinaryObject,
                    'fields': {
                        'question_id': String,
                        'subject': String,
                        'assessment': String,
                        'topic': String,
                        'subtopic': String,
                        'difficulty': Float,
                        'question_hash': String,
                        'data': BinaryObject
                    },
                    'indexes': [
                        {'name': 'idx_subject', 'fields': ['subject']},
                        {'name': 'idx_assessment', 'fields': ['assessment']},
                        {'name': 'idx_topic', 'fields': ['subject', 'topic']},
                        {'name': 'idx_difficulty', 'fields': ['difficulty']},
                        {'name': 'idx_hash', 'fields': ['question_hash']}
                    ]
                }]
            }
            self.cache = self.client.get_or_create_cache(cache_config)
            logger.info("Initialized Ignite cache for questions")
        except Exception as e:
            logger.error(f"Error initializing Ignite: {e}")
            raise

    def save_student(self, student: Student) -> bool:
        """Save student data to dictionary"""
        try:
            with dict_lock:
                self.students[student.id] = copy.deepcopy(student)
                logger.info(f"Saved student {student.id} to dictionary")
                return True
        except Exception as e:
            logger.error(f"Error saving student {student.id}: {e}")
            return False

    def get_student(self, student_id: str) -> Optional[Student]:
        """Get student from dictionary with caching"""
        cache_key = f"student_{student_id}"
        with self.cache_lock:
            if cache_key in self.cache:
                return copy.deepcopy(self.cache[cache_key])
        
        try:
            with dict_lock:
                student = self.students.get(student_id)
                if student:
                    with self.cache_lock:
                        self.cache[cache_key] = copy.deepcopy(student)
                    return copy.deepcopy(student)
            return None
        except Exception as e:
            logger.error(f"Error retrieving student {student_id}: {e}")
            return None

    def bulk_insert_questions(self, questions: List[QuestionData]) -> bool:
        """Bulk insert questions to Ignite with deduplication"""
        try:
            # Check for existing question hashes
            existing_hashes = set()
            if questions:
                placeholders = ','.join(['?'] * len(questions))
                query = f"SELECT question_hash FROM questions WHERE question_hash IN ({placeholders})"
                cursor = self.cache.query(query, values=[q.question_hash for q in questions])
                existing_hashes = {row['question_hash'] for row in cursor}
            
            # Filter out duplicates
            new_questions = [q for q in questions if q.question_hash not in existing_hashes]
            if not new_questions:
                return True
            
            # Bulk insert to Ignite
            for q in new_questions:
                question_data = pickle.dumps(q)
                self.cache.put(
                    q.question_id,
                    {
                        'question_id': q.question_id,
                        'subject': q.subject,
                        'assessment': q.assessment,
                        'topic': q.topic,
                        'subtopic': q.subtopic,
                        'difficulty': q.difficulty,
                        'question_hash': q.question_hash,
                        'data': question_data
                    }
                )
            
            logger.info(f"Inserted {len(new_questions)} new questions to Ignite")
            return True
        except Exception as e:
            logger.error(f"Error bulk inserting questions to Ignite: {e}")
            return False

    @lru_cache(maxsize=1000)
    def get_questions_by_criteria(self, subject: str, assessment: str, topic: str = None, 
                                 subtopic: str = None, limit: int = None) -> List[QuestionData]:
        """Get questions from Ignite by criteria with caching"""
        try:
            query = "SELECT data FROM questions WHERE subject = ? AND assessment = ?"
            params = [subject, assessment]
            
            if topic:
                query += " AND topic = ?"
                params.append(topic)
            if subtopic:
                query += " AND subtopic = ?"
                params.append(subtopic)
            if limit:
                query += f" LIMIT {limit}"
            
            cursor = self.cache.query(query, values=params)
            questions = [pickle.loads(row['data']) for row in cursor]
            
            logger.info(f"Retrieved {len(questions)} questions from Ignite")
            return questions
        except Exception as e:
            logger.error(f"Error retrieving questions from Ignite: {e}")
            return []

    def record_attempt(self, attempt: AttemptRecord) -> bool:
        """Record attempt in dictionary"""
        try:
            with dict_lock:
                self.attempts[attempt.id] = copy.deepcopy(attempt)
                logger.info(f"Recorded attempt {attempt.id} for student {attempt.student_id}")
                return True
        except Exception as e:
            logger.error(f"Error recording attempt: {e}")
            return False

    def close(self):
        """Close Ignite connection"""
        try:
            self.client.close()
            logger.info("Closed Ignite connection")
        except Exception as e:
            logger.error(f"Error closing Ignite connection: {e}")

# ------------------------------------------------------------------------------
# Question Loader (Adapted for Ignite)
# ------------------------------------------------------------------------------

class QuestionLoader:
    """High-performance question loader with caching and parallel processing"""
    
    def __init__(self, datasets_path: str = CONFIG['DATASETS_PATH']):
        self.datasets_path = Path(datasets_path)
        self.cache_path = Path(CONFIG['CACHE_PATH'])
        self.db = DatabaseManager()
        
    def discover_datasets(self) -> Dict[Tuple[str, str], Path]:
        datasets = {}
        if not self.datasets_path.exists():
            logger.error(f"Datasets path {self.datasets_path} does not exist")
            return datasets
        for file_path in self.datasets_path.glob("*_*.json"):
            name_parts = file_path.stem.split('_')
            if len(name_parts) >= 2:
                subject = '_'.join(name_parts[:-1]).lower()
                assessment = name_parts[-1].upper()
                datasets[(subject, assessment)] = file_path
        logger.info(f"Discovered {len(datasets)} datasets")
        return datasets

    def load_dataset_file(self, file_path: Path, max_questions: int = None) -> List[QuestionData]:
        cache_file = self.cache_path / f"{file_path.stem}_processed.pkl"
        if cache_file.exists() and cache_file.stat().st_mtime > file_path.stat().st_mtime:
            try:
                with open(cache_file, 'rb') as f:
                    questions = pickle.load(f)
                logger.info(f"Loaded {len(questions)} questions from cache: {file_path.name}")
                return questions[:max_questions] if max_questions else questions
            except Exception as e:
                logger.warning(f"Cache file corrupted, reloading: {e}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        questions = []
        seen_hashes = set()
        for item in raw_data:
            try:
                question = QuestionData.from_json(item)
                if question.question_hash not in seen_hashes:
                    questions.append(question)
                    seen_hashes.add(question.question_hash)
                if max_questions and len(questions) >= max_questions:
                    break
            except Exception as e:
                logger.warning(f"Error processing question in {file_path.name}: {e}")
                continue
        
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(questions, f)
        except Exception as e:
            logger.warning(f"Could not cache questions: {e}")
        
        logger.info(f"Loaded {len(questions)} questions from: {file_path.name}")
        return questions

    def load_all_datasets(self, max_questions_per_file: int = None, parallel: bool = True) -> Dict[Tuple[str, str], List[QuestionData]]:
        datasets = self.discover_datasets()
        all_questions = {}
        if not datasets:
            return all_questions
        if parallel and len(datasets) > 1:
            with ThreadPoolExecutor(max_workers=CONFIG['THREAD_POOL_SIZE']) as executor:
                future_to_key = {
                    executor.submit(self.load_dataset_file, path, max_questions_per_file): key
                    for key, path in datasets.items()
                }
                for future in as_completed(future_to_key):
                    key = future_to_key[future]
                    try:
                        questions = future.result()
                        if questions:
                            all_questions[key] = questions
                            self.db.bulk_insert_questions(questions)
                    except Exception as e:
                        logger.error(f"Error loading dataset {key}: {e}")
        else:
            for key, path in datasets.items():
                questions = self.load_dataset_file(path, max_questions_per_file)
                if questions:
                    all_questions[key] = questions
                    self.db.bulk_insert_questions(questions)
        
        total_questions = sum(len(q_list) for q_list in all_questions.values())
        logger.info(f"Loaded total of {total_questions} questions across {len(all_questions)} datasets")
        return all_questions

# ------------------------------------------------------------------------------
# Similarity Engine (Unchanged)
# ------------------------------------------------------------------------------

class SimilarityEngine:
    def __init__(self, cache_size: int = CONFIG['SIMILARITY_CACHE_SIZE']):
        self.cache_size = cache_size
        self.vectorizers = {}
        self.similarity_cache = {}
        self.cache_lock = threading.Lock()

    @lru_cache(maxsize=100)
    def get_vectorizer(self, subject: str, assessment: str) -> TfidfVectorizer:
        key = (subject, assessment)
        if key not in self.vectorizers:
            self.vectorizers[key] = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2)
            )
        return self.vectorizers[key]

    def compute_similarities(self, questions: List[QuestionData], target_questions: List[QuestionData] = None) -> np.ndarray:
        if not questions:
            return np.array([])
        question_ids = sorted([q.question_id for q in questions])
        cache_key = hashlib.md5(''.join(question_ids).encode()).hexdigest()
        with self.cache_lock:
            if cache_key in self.similarity_cache:
                return self.similarity_cache[cache_key]
        
        grouped = defaultdict(list)
        for q in questions:
            grouped[(q.subject, q.assessment)].append(q)
        
        all_similarities = []
        for (subject, assessment), group_questions in grouped.items():
            try:
                texts = [f"{q.question} {q.topic} {q.subtopic}" for q in group_questions]
                vectorizer = self.get_vectorizer(subject, assessment)
                if not hasattr(vectorizer, 'vocabulary_') or not vectorizer.vocabulary_:
                    tfidf_matrix = vectorizer.fit_transform(texts)
                else:
                    tfidf_matrix = vectorizer.transform(texts)
                similarities = cosine_similarity(tfidf_matrix)
                all_similarities.append(similarities)
            except Exception as e:
                logger.warning(f"Error computing similarities for {subject}-{assessment}: {e}")
                n = len(group_questions)
                all_similarities.append(np.eye(n))
        
        final_similarities = np.block_diag(*all_similarities) if all_similarities else np.eye(len(questions))
        with self.cache_lock:
            if len(self.similarity_cache) >= self.cache_size:
                oldest_key = next(iter(self.similarity_cache))
                del self.similarity_cache[oldest_key]
            self.similarity_cache[cache_key] = final_similarities
        return final_similarities

# ------------------------------------------------------------------------------
# Adaptive AI Analyzer (Adapted for Dictionary and Ignite)
# ------------------------------------------------------------------------------

# ... (Imports and other classes unchanged)

class AdaptiveAIAnalyser:
    def __init__(self):
        self.db = DatabaseManager()
        self.loader = QuestionLoader()
        self.similarity_engine = SimilarityEngine()
        self.sampling = SubjectThompsonSampling()
        self.datasets = self.loader.load_all_datasets(max_questions_per_file=5000)
        self.available_subjects = set()
        self.available_assessments = set()
        self.subject_assessments = defaultdict(set)
        for (subject, assessment) in self.datasets.keys():
            self.available_subjects.add(subject)
            self.available_assessments.add(assessment)
            self.subject_assessments[subject].add(assessment)
        logger.info(f"Initialized with {len(self.available_subjects)} subjects, "
                   f"{len(self.available_assessments)} assessments")
        # Track recently selected topics for anti-repetition
        self.recent_topics = defaultdict(list)

    def get_available_subjects(self) -> List[str]:
        return sorted(list(self.available_subjects))

    def get_available_assessments(self, subject: str = None) -> List[str]:
        if subject:
            return sorted(list(self.subject_assessments.get(subject, set())))
        return sorted(list(self.available_assessments))

    def get_subject_topics(self, subject: str, assessment: str) -> List[str]:
        questions = self.db.get_questions_by_criteria(subject, assessment)
        topics = set(q.topic for q in questions)
        return sorted(list(topics))

    def register_student(self, student_id: str, preferred_subjects: List[str] = None, 
                        preferred_assessments: List[str] = None) -> bool:
        try:
            existing_student = self.db.get_student(student_id)
            if existing_student:
                return True
            student = Student(id=student_id)
            if preferred_subjects:
                student.preferred_subjects = [s for s in preferred_subjects if s in self.available_subjects]
            if preferred_assessments:
                student.preferred_assessments = [a for a in preferred_assessments if a in self.available_assessments]
            return self.db.save_student(student)
        except Exception as e:
            logger.error(f"Error registering student {student_id}: {e}")
            return False

    def select_adaptive_questions(self, student_id: str, subject: str, assessment: str,
                                 topic: str = None, batch_size: int = CONFIG['BATCH_SIZE']) -> List[QuestionData]:
        """Select questions using Thompson Sampling, ability matching, anti-repetition, and 10% randomization, avoiding previously attempted questions."""
        try:
            student = self.db.get_student(student_id)
            if not student:
                logger.warning(f"Student {student_id} not found")
                return []
            
            # Get questions based on hierarchy: assessment -> subject -> topic (if provided)
            questions = self.db.get_questions_by_criteria(
                subject=subject, 
                assessment=assessment, 
                topic=topic,
                limit=min(CONFIG['MAX_QUESTIONS_IN_MEMORY'], batch_size * 10)
            )
            if not questions:
                return []
            
            # Exclude previously attempted questions
            attempted_question_ids = {attempt.question_id for attempt in student.performance_history}
            questions = [q for q in questions if q.question_id not in attempted_question_ids]
            if not questions:
                logger.warning(f"No unattempted questions available for {subject}-{assessment}")
                return []
            
            # Initialize scores
            scored_questions = []
            student_ability = student.subject_abilities.get(f"{subject}_{assessment}", 0.5)
            recent_topics = self.recent_topics[student_id][-10:]  # Track last 10 topics
            
            for question in questions:
                # Exploitation: Ability-difficulty matching (70% weight)
                difficulty_match = 1.0 - abs(question.difficulty - student_ability)
                
                # Exploration: Thompson Sampling (20% weight)
                bandit_key = f"{student_id}_{subject}_{assessment}_{question.topic}"
                exploration_score = self.sampling.sample(bandit_key)
                
                # Randomization: Controlled randomness (10% weight)
                random_score = random.random()
                
                # Anti-repetition penalty: Reduce score for recently used topics
                repetition_penalty = 0.5 if question.topic in recent_topics else 1.0
                
                # Combine scores
                final_score = (0.7 * difficulty_match + 0.2 * exploration_score + 0.1 * random_score) * repetition_penalty
                scored_questions.append((question, final_score))
            
            # Sort and select top questions
            scored_questions.sort(key=lambda x: x[1], reverse=True)
            selected = [q for q, _ in scored_questions[:batch_size]]
            
            # Update recent topics for anti-repetition
            with dict_lock:
                for q in selected:
                    self.recent_topics[student_id].append(q.topic)
                    if len(self.recent_topics[student_id]) > 10:
                        self.recent_topics[student_id].pop(0)
            
            # Update Thompson Sampling parameters based on selection
            for q in selected:
                bandit_key = f"{student_id}_{subject}_{assessment}_{q.topic}"
                reward = 1.0 if abs(q.difficulty - student_ability) < 0.2 else 0.0
                self.sampling.update(bandit_key, reward)
            
            logger.info(f"Selected {len(selected)} questions for {student_id}")
            return selected
        except Exception as e:
            logger.error(f"Error selecting questions: {e}")
            return []

    def record_attempt(self, student_id: str, question_id: str, correct: bool,
                      time_taken: int, confidence_level: int) -> bool:
        try:
            questions = self.db.get_questions_by_criteria(question_id=question_id)
            if not questions:
                logger.warning(f"Question {question_id} not found")
                return False
            question = questions[0]
            attempt = AttemptRecord(
                id=f"att_{int(time.time() * 1000)}_{student_id}",
                student_id=student_id,
                question_id=question_id,
                timestamp=datetime.now(timezone.utc),
                correct=correct,
                time_taken=time_taken,
                difficulty=question.difficulty,
                subject=question.subject,
                topic=question.topic,
                subtopic=question.subtopic,
                confidence_level=confidence_level,
                assessment=question.assessment
            )
            success = self.db.record_attempt(attempt)
            if success:
                self._update_student_stats_async(student_id, attempt)
            return success
        except Exception as e:
            logger.error(f"Error recording attempt: {e}")
            return False

    def _update_student_stats_async(self, student_id: str, attempt: AttemptRecord):
        try:
            student = self.db.get_student(student_id)
            if student:
                student.performance_history.append(attempt)
                key = f"{attempt.subject}_{attempt.assessment}"
                current_ability = student.subject_abilities.get(key, 0.5)
                lr = 0.1
                if attempt.correct:
                    new_ability = current_ability + lr * (attempt.difficulty - current_ability)
                else:
                    new_ability = current_ability - lr * (attempt.difficulty - current_ability)
                student.subject_abilities[key] = max(0.0, min(1.0, new_ability))
                
                # Update Thompson Sampling for topic
                bandit_key = f"{student_id}_{attempt.subject}_{attempt.assessment}_{attempt.topic}"
                reward = 1.0 if attempt.correct else 0.0
                self.sampling.update(bandit_key, reward)
                
                self.db.save_student(student)
        except Exception as e:
            logger.error(f"Error updating student stats: {e}")

    def get_performance_analytics(self, student_id: str, subject: str = None, 
                                assessment: str = None) -> Dict:
        try:
            student = self.db.get_student(student_id)
            if not student:
                return {}
            attempts = student.performance_history
            if subject:
                attempts = [a for a in attempts if a.subject == subject]
            if assessment:
                attempts = [a for a in attempts if a.assessment == assessment]
            if not attempts:
                return {"message": "No performance data available"}
            total_attempts = len(attempts)
            correct_attempts = sum(1 for a in attempts if a.correct)
            accuracy = correct_attempts / total_attempts
            avg_time = np.mean([a.time_taken for a in attempts])
            difficulties = [a.difficulty for a in attempts]
            avg_difficulty = np.mean(difficulties)
            recent_attempts = attempts[-20:]
            recent_accuracy = sum(1 for a in recent_attempts if a.correct) / len(recent_attempts) if recent_attempts else 0
            subject_breakdown = defaultdict(lambda: {"attempts": 0, "correct": 0})
            for attempt in attempts:
                key = f"{attempt.subject}_{attempt.assessment}"
                subject_breakdown[key]["attempts"] += 1
                if attempt.correct:
                    subject_breakdown[key]["correct"] += 1
            for key in subject_breakdown:
                data = subject_breakdown[key]
                data["accuracy"] = data["correct"] / data["attempts"] if data["attempts"] > 0 else 0
            return {
                "total_attempts": total_attempts,
                "overall_accuracy": accuracy,
                "recent_accuracy": recent_accuracy,
                "average_time": avg_time,
                "average_difficulty": avg_difficulty,
                "subject_breakdown": dict(subject_breakdown),
                "performance_trend": "improving" if recent_accuracy > accuracy else "declining" if recent_accuracy < accuracy else "stable"
            }
        except Exception as e:
            logger.error(f"Error getting performance analytics: {e}")
            return {}

    def get_learning_recommendations(self, student_id: str, subject: str = None, 
                                   assessment: str = None) -> List[str]:
        try:
            analytics = self.get_performance_analytics(student_id, subject, assessment)
            recommendations = []
            if not analytics or "message" in analytics:
                recommendations.append("🎯 Start practicing to get personalized recommendations!")
                return recommendations
            accuracy = analytics["overall_accuracy"]
            recent_accuracy = analytics["recent_accuracy"]
            avg_time = analytics["average_time"]
            if accuracy < 0.5:
                recommendations.append("📚 Focus on fundamental concepts - try easier questions first")
            elif accuracy > 0.85:
                recommendations.append("🚀 Excellent progress! Challenge yourself with harder questions")
            if avg_time > 120:
                recommendations.append("⏱️ Work on speed - try timed practice sessions")
            elif avg_time < 30:
                recommendations.append("🤔 Take more time to think through problems carefully")
            if analytics["performance_trend"] == "declining":
                recommendations.append("📈 Review recent mistakes and focus on weak areas")
            elif analytics["performance_trend"] == "improving":
                recommendations.append("🎉 Great improvement! Keep up the momentum")
            subject_breakdown = analytics.get("subject_breakdown", {})
            if subject_breakdown:
                weak_areas = [k for k, v in subject_breakdown.items() if v["accuracy"] < 0.6 and v["attempts"] >= 5]
                strong_areas = [k for k, v in subject_breakdown.items() if v["accuracy"] > 0.8 and v["attempts"] >= 5]
                if weak_areas:
                    subjects = [area.split('_')[0] for area in weak_areas[:2]]
                    recommendations.append(f"🎯 Focus on: {', '.join(subjects)}")
                if strong_areas and len(recommendations) < 3:
                    recommendations.append("🗺️ Explore new topics in your strong subjects")
            return recommendations[:5]
        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
            return ["Unable to generate recommendations at this time."]

# ... (Other classes unchanged: SubjectThompsonSampling, InteractiveInterface, main)

# ------------------------------------------------------------------------------
# Thompson Sampling (Unchanged)
# ------------------------------------------------------------------------------

class SubjectThompsonSampling:
    def __init__(self):
        self.bandits = defaultdict(lambda: {"alpha": 1.0, "beta": 1.0, "samples": []})
        self.lock = threading.Lock()

    def sample(self, bandit_key: str) -> float:
        try:
            with self.lock:
                bandit = self.bandits[bandit_key]
                sample = np.random.beta(bandit["alpha"], bandit["beta"])
                bandit["samples"].append(sample)
                if len(bandit["samples"]) > 100:
                    bandit["samples"] = bandit["samples"][-100:]
                return sample
        except Exception as e:
            logger.warning(f"Error sampling bandit {bandit_key}: {e}")
            return 0.5

    def update(self, bandit_key: str, reward: float):
        try:
            with self.lock:
                bandit = self.bandits[bandit_key]
                bandit["alpha"] += reward
                bandit["beta"] += (1.0 - reward)
        except Exception as e:
            logger.warning(f"Error updating bandit {bandit_key}: {e}")

# ------------------------------------------------------------------------------
# Interactive Interface (Minimally Adapted)
# ------------------------------------------------------------------------------

class InteractiveInterface:
    def __init__(self):
        self.analyzer = AdaptiveAIAnalyser()
        self.current_student = None
        self.session_stats = defaultdict(int)

    def display_welcome(self):
        print("\n" + "="*70)
        print("🎓 ENHANCED ADAPTIVE LEARNING SYSTEM (IGNITE)")
        print("="*70)
        print(f"📊 Available Subjects: {len(self.analyzer.available_subjects)}")
        print(f"📝 Available Assessments: {len(self.analyzer.available_assessments)}")
        print(f"💾 Database: Apache Ignite at {CONFIG['IGNITE_HOST']}:{CONFIG['IGNITE_PORT']}")
        print("="*70)

    def get_student_login(self) -> Optional[str]:
        while True:
            try:
                student_id = input("\n👤 Enter your Student ID: ").strip()
                if not student_id:
                    print("❌ Student ID cannot be empty")
                    continue
                existing = self.analyzer.db.get_student(student_id)
                if existing:
                    print(f"✅ Welcome back, {student_id}!")
                    self.current_student = student_id
                    return student_id
                print(f"🆕 New student detected: {student_id}")
                subjects = self.analyzer.get_available_subjects()
                assessments = self.analyzer.get_available_assessments()
                print(f"\nAvailable subjects: {', '.join(subjects)}")
                preferred_subjects = input("Enter preferred subjects (comma-separated, or press Enter for all): ").strip()
                print(f"\nAvailable assessments: {', '.join(assessments)}")
                preferred_assessments = input("Enter preferred assessments (comma-separated, or press Enter for all): ").strip()
                pref_subjects = [s.strip().lower() for s in preferred_subjects.split(',')] if preferred_subjects else subjects
                pref_assessments = [a.strip().upper() for a in preferred_assessments.split(',')] if preferred_assessments else assessments
                success = self.analyzer.register_student(student_id, pref_subjects, pref_assessments)
                if success:
                    print(f"✅ Student {student_id} registered successfully!")
                    self.current_student = student_id
                    return student_id
                else:
                    print("❌ Failed to register student. Please try again.")
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                return None
            except Exception as e:
                print(f"❌ Error: {e}")

    def select_subject_assessment(self) -> Optional[Tuple[str, str]]:
        try:
            subjects = self.analyzer.get_available_subjects()
            print(f"\n📚 Available Subjects ({len(subjects)}):")
            for i, subject in enumerate(subjects, 1):
                assessments = self.analyzer.get_available_assessments(subject)
                print(f"  {i}. {subject.title()} ({len(assessments)} assessments)")
            while True:
                choice = input(f"\nSelect subject (1-{len(subjects)}) or type name: ").strip()
                if choice.isdigit():
                    idx = int(choice) - 1
                    if 0 <= idx < len(subjects):
                        selected_subject = subjects[idx]
                    else:
                        print("❌ Invalid selection")
                        continue
                else:
                    matches = [s for s in subjects if choice.lower() in s.lower()]
                    if len(matches) == 1:
                        selected_subject = matches[0]
                    elif len(matches) > 1:
                        print(f"❌ Ambiguous selection. Matches: {', '.join(matches)}")
                        continue
                    else:
                        print("❌ Subject not found")
                        continue
                assessments = self.analyzer.get_available_assessments(selected_subject)
                if not assessments:
                    print(f"❌ No assessments available for {selected_subject}")
                    continue
                print(f"\n📝 Available Assessments for {selected_subject.title()}:")
                for i, assessment in enumerate(assessments, 1):
                    print(f"  {i}. {assessment}")
                while True:
                    try:
                        assess_choice = input(f"Select assessment (1-{len(assessments)}): ").strip()
                        assess_idx = int(assess_choice) - 1
                        if 0 <= assess_idx < len(assessments):
                            selected_assessment = assessments[assess_idx]
                            return (selected_subject, selected_assessment)
                        else:
                            print("❌ Invalid assessment selection")
                    except ValueError:
                        print("❌ Please enter a valid number")
                # except ValueError:
                #     print("❌ Invalid input")
        except Exception as e:
            logger.error(f"Error in subject/assessment selection: {e}")
            return None

    def conduct_learning_session(self, subject: str, assessment: str, batch_size: int = 10):
        try:
            print(f"\n🎯 Starting Learning Session: {subject.title()} - {assessment}")
            print("="*50)
            session_correct = 0
            session_total = 0
            start_time = time.time()
            while True:
                questions = self.analyzer.select_adaptive_questions(
                    self.current_student, subject, assessment, batch_size=batch_size
                )
                if not questions:
                    print("❌ No questions available for this combination")
                    break
                print(f"\n📝 New batch: {len(questions)} questions")
                for i, question in enumerate(questions, 1):
                    try:
                        print(f"\n{'-'*50}")
                        print(f"Question {i}/{len(questions)} | Difficulty: {question.difficulty:.2f}")
                        print(f"Topic: {question.topic.title()}")
                        print(f"\n{question.question}")
                        if question.options:
                            print("\nOptions:")
                            for key, value in question.options.items():
                                print(f"  {key}: {value}")
                            while True:
                                answer = input(f"\nYour answer ({'/'.join(question.options.keys())}): ").strip().upper()
                                if answer in question.options:
                                    break
                                print("❌ Invalid option. Please try again.")
                        else:
                            answer = input("\nYour answer: ").strip()
                        while True:
                            try:
                                confidence = int(input("Confidence level (1-5): "))
                                if 1 <= confidence <= 5:
                                    break
                                print("❌ Please enter 1-5")
                            except ValueError:
                                print("❌ Please enter a number")
                        correct = (answer == question.correct)
                        session_correct += int(correct)
                        session_total += 1
                        time_taken = random.randint(30, 180)  # Simulated
                        self.analyzer.record_attempt(
                            self.current_student, question.question_id, 
                            correct, time_taken, confidence
                        )
                        if correct:
                            print("✅ Correct! Well done!")
                        else:
                            print(f"❌ Incorrect. The correct answer is: {question.correct}")
                        accuracy = session_correct / session_total
                        print(f"📊 Session Accuracy: {accuracy:.1%} ({session_correct}/{session_total})")
                    except KeyboardInterrupt:
                        print("\n⚠️ Session interrupted")
                        return
                    except Exception as e:
                        print(f"⚠️ Error with question: {e}")
                        continue
                elapsed_time = time.time() - start_time
                print(f"\n📊 Batch Summary:")
                print(f"   Accuracy: {session_correct/session_total:.1%}")
                print(f"   Time Elapsed: {elapsed_time/60:.1f} minutes")
                print(f"   Questions Completed: {session_total}")
                if input("\nContinue with next batch? (y/n): ").lower() != 'y':
                    break
        except Exception as e:
            logger.error(f"Error in learning session: {e}")
            print(f"❌ Session error: {e}")

    def show_performance_dashboard(self):
        try:
            if not self.current_student:
                print("❌ No student logged in")
                return
            print(f"\n📊 Performance Dashboard for {self.current_student}")
            print("="*60)
            overall_analytics = self.analyzer.get_performance_analytics(self.current_student)
            if not overall_analytics or "message" in overall_analytics:
                print("📝 No performance data available yet. Start practicing!")
                return
            print(f"🎯 Overall Performance:")
            print(f"   Total Attempts: {overall_analytics['total_attempts']}")
            print(f"   Overall Accuracy: {overall_analytics['overall_accuracy']:.1%}")
            print(f"   Recent Accuracy: {overall_analytics['recent_accuracy']:.1%}")
            print(f"   Average Time: {overall_analytics['average_time']:.1f} seconds")
            print(f"   Trend: {overall_analytics['performance_trend'].title()}")
            subject_breakdown = overall_analytics.get('subject_breakdown', {})
            if subject_breakdown:
                print(f"\n📚 Subject Performance:")
                for subject_assess, stats in subject_breakdown.items():
                    subject, assessment = subject_assess.split('_', 1)
                    accuracy = stats['accuracy']
                    attempts = stats['attempts']
                    print(f"   {subject.title()} ({assessment}): {accuracy:.1%} ({attempts} attempts)")
            recommendations = self.analyzer.get_learning_recommendations(self.current_student)
            if recommendations:
                print(f"\n💡 Personalized Recommendations:")
                for i, rec in enumerate(recommendations, 1):
                    print(f"   {i}. {rec}")
            input("\nPress Enter to continue...")
        except Exception as e:
            logger.error(f"Error showing dashboard: {e}")
            print(f"❌ Dashboard error: {e}")

    def main_menu(self):
        while True:
            try:
                print(f"\n📚 Main Menu - Student: {self.current_student}")
                print("="*50)
                print("1. 🎯 Start Learning Session")
                print("2. 📊 View Performance Dashboard")
                print("3. 💡 Get Learning Recommendations")
                print("4. 🔄 Switch Student")
                print("5. 🚪 Exit")
                choice = input("\nEnter your choice (1-5): ").strip()
                if choice == "1":
                    result = self.select_subject_assessment()
                    if result:
                        subject, assessment = result
                        batch_size = CONFIG['BATCH_SIZE']
                        try:
                            custom_batch = input(f"Batch size (default {batch_size}): ").strip()
                            if custom_batch.isdigit():
                                batch_size = min(int(custom_batch), 50)
                        except:
                            pass
                        self.conduct_learning_session(subject, assessment, batch_size)
                elif choice == "2":
                    self.show_performance_dashboard()
                elif choice == "3":
                    result = self.select_subject_assessment()
                    if result:
                        subject, assessment = result
                        recommendations = self.analyzer.get_learning_recommendations(
                            self.current_student, subject, assessment
                        )
                        print(f"\n💡 Recommendations for {subject.title()} - {assessment}:")
                        for i, rec in enumerate(recommendations, 1):
                            print(f"   {i}. {rec}")
                        input("\nPress Enter to continue...")
                elif choice == "4":
                    new_student = self.get_student_login()
                    if not new_student:
                        break
                elif choice == "5":
                    print("\n👋 Thank you for using the Enhanced Learning System!")
                    self.analyzer.db.close()
                    break
                else:
                    print("❌ Invalid choice. Please select 1-5.")
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                self.analyzer.db.close()
                break
            except Exception as e:
                logger.error(f"Menu error: {e}")
                print(f"❌ An error occurred: {e}")

    def run(self):
        try:
            self.display_welcome()
            student_id = self.get_student_login()
            if not student_id:
                return
            self.main_menu()
        except Exception as e:
            logger.error(f"Critical error: {e}")
            print(f"❌ Critical error: {e}")
            self.analyzer.db.close()

# ------------------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------------------

def main():
    try:
        interface = InteractiveInterface()
        interface.run()
    except KeyboardInterrupt:
        print("\n👋 Application interrupted. Goodbye!")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"❌ Fatal error: {e}")
        print("Please check the logs for more information.")

if __name__ == "__main__":
    main()