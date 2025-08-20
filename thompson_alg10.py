import json
import os
import sqlite3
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
import asyncio
import aiofiles

# Suppress warnings and setup logging
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Configuration constants
CONFIG = {
    'DATABASE_PATH': 'learning_system.db',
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

# Thread lock for database operations
db_lock = threading.Lock()

# ------------------------------------------------------------------------------
# Enhanced Data Classes with Validation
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
        
        # Validate difficulty
        self.difficulty = max(0.0, min(1.0, self.difficulty))
        
        # Normalize strings
        self.subject = self.subject.lower().strip()
        self.topic = self.topic.lower().strip()
        self.subtopic = self.subtopic.lower().strip()
        self.assessment = self.assessment.upper().strip()

    def _compute_hash(self) -> str:
        """Compute hash for question deduplication"""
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

# ------------------------------------------------------------------------------
# High-Performance Database Manager
# ------------------------------------------------------------------------------

class DatabaseManager:
    """SQLite-based database manager with connection pooling and caching"""
    
    def __init__(self, db_path: str = CONFIG['DATABASE_PATH']):
        self.db_path = db_path
        self._local = threading.local()
        self.init_database()
        self.cache = {}
        self.cache_lock = threading.Lock()

    def get_connection(self):
        """Get thread-local database connection"""
        if not hasattr(self._local, 'connection'):
            self._local.connection = sqlite3.connect(
                self.db_path, 
                check_same_thread=False,
                timeout=30.0
            )
            self._local.connection.row_factory = sqlite3.Row
            # Enable WAL mode for better concurrency
            self._local.connection.execute("PRAGMA journal_mode=WAL")
            self._local.connection.execute("PRAGMA synchronous=NORMAL")
            self._local.connection.execute("PRAGMA cache_size=10000")
        return self._local.connection

    def init_database(self):
        """Initialize database tables with indexes"""
        with db_lock:
            conn = self.get_connection()
            
            # Students table
            conn.execute('''
                CREATE TABLE IF NOT EXISTS students (
                    id TEXT PRIMARY KEY,
                    data BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Questions table with indexes
            conn.execute('''
                CREATE TABLE IF NOT EXISTS questions (
                    question_id TEXT PRIMARY KEY,
                    subject TEXT,
                    assessment TEXT,
                    topic TEXT,
                    subtopic TEXT,
                    difficulty REAL,
                    question_hash TEXT,
                    data BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Attempts table with indexes
            conn.execute('''
                CREATE TABLE IF NOT EXISTS attempts (
                    id TEXT PRIMARY KEY,
                    student_id TEXT,
                    question_id TEXT,
                    subject TEXT,
                    assessment TEXT,
                    timestamp TIMESTAMP,
                    correct BOOLEAN,
                    time_taken INTEGER,
                    confidence_level INTEGER,
                    FOREIGN KEY (student_id) REFERENCES students(id),
                    FOREIGN KEY (question_id) REFERENCES questions(question_id)
                )
            ''')
            
            # Learning rooms table
            conn.execute('''
                CREATE TABLE IF NOT EXISTS learning_rooms (
                    id TEXT PRIMARY KEY,
                    student_id TEXT,
                    subject TEXT,
                    assessment TEXT,
                    data BLOB,
                    active BOOLEAN DEFAULT TRUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (student_id) REFERENCES students(id)
                )
            ''')
            
            # Create indexes for better query performance
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_questions_subject ON questions(subject)",
                "CREATE INDEX IF NOT EXISTS idx_questions_assessment ON questions(assessment)",
                "CREATE INDEX IF NOT EXISTS idx_questions_topic ON questions(subject, topic)",
                "CREATE INDEX IF NOT EXISTS idx_questions_difficulty ON questions(difficulty)",
                "CREATE INDEX IF NOT EXISTS idx_questions_hash ON questions(question_hash)",
                "CREATE INDEX IF NOT EXISTS idx_attempts_student ON attempts(student_id)",
                "CREATE INDEX IF NOT EXISTS idx_attempts_subject ON attempts(subject, assessment)",
                "CREATE INDEX IF NOT EXISTS idx_attempts_timestamp ON attempts(timestamp)",
                "CREATE INDEX IF NOT EXISTS idx_rooms_student ON learning_rooms(student_id)",
            ]
            
            for index_sql in indexes:
                conn.execute(index_sql)
            
            conn.commit()

    def save_student(self, student) -> bool:
        """Save student data to database"""
        try:
            with db_lock:
                conn = self.get_connection()
                student_data = pickle.dumps(student)
                
                conn.execute('''
                    INSERT OR REPLACE INTO students (id, data, last_updated)
                    VALUES (?, ?, ?)
                ''', (student.id, student_data, datetime.now(timezone.utc)))
                
                conn.commit()
                
                # Update cache
                with self.cache_lock:
                    self.cache[f"student_{student.id}"] = student
                
                return True
        except Exception as e:
            logger.error(f"Error saving student {student.id}: {e}")
            return False

    def get_student(self, student_id: str):
        """Get student from database with caching"""
        cache_key = f"student_{student_id}"
        
        # Check cache first
        with self.cache_lock:
            if cache_key in self.cache:
                return copy.deepcopy(self.cache[cache_key])
        
        try:
            conn = self.get_connection()
            cursor = conn.execute(
                'SELECT data FROM students WHERE id = ?', 
                (student_id,)
            )
            row = cursor.fetchone()
            
            if row:
                student = pickle.loads(row['data'])
                # Cache the result
                with self.cache_lock:
                    self.cache[cache_key] = student
                return copy.deepcopy(student)
            
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving student {student_id}: {e}")
            return None

    def bulk_insert_questions(self, questions: List[QuestionData]) -> bool:
        """Bulk insert questions with deduplication"""
        try:
            with db_lock:
                conn = self.get_connection()
                
                # Check for existing question hashes
                existing_hashes = set()
                if questions:
                    hash_placeholders = ','.join('?' * len(questions))
                    cursor = conn.execute(
                        f'SELECT question_hash FROM questions WHERE question_hash IN ({hash_placeholders})',
                        [q.question_hash for q in questions]
                    )
                    existing_hashes = {row['question_hash'] for row in cursor.fetchall()}
                
                # Filter out duplicates
                new_questions = [q for q in questions if q.question_hash not in existing_hashes]
                
                if not new_questions:
                    return True
                
                # Bulk insert
                question_data = []
                for q in new_questions:
                    question_data.append((
                        q.question_id, q.subject, q.assessment, q.topic, 
                        q.subtopic, q.difficulty, q.question_hash, pickle.dumps(q)
                    ))
                
                conn.executemany('''
                    INSERT OR IGNORE INTO questions 
                    (question_id, subject, assessment, topic, subtopic, difficulty, question_hash, data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', question_data)
                
                conn.commit()
                logger.info(f"Inserted {len(new_questions)} new questions, skipped {len(existing_hashes)} duplicates")
                return True
                
        except Exception as e:
            logger.error(f"Error bulk inserting questions: {e}")
            return False

    @lru_cache(maxsize=1000)
    def get_questions_by_criteria(self, subject: str, assessment: str, topic: str = None, 
                                 subtopic: str = None, limit: int = None) -> List[QuestionData]:
        """Get questions by criteria with caching"""
        try:
            conn = self.get_connection()
            
            query = 'SELECT data FROM questions WHERE subject = ? AND assessment = ?'
            params = [subject, assessment]
            
            if topic:
                query += ' AND topic = ?'
                params.append(topic)
            
            if subtopic:
                query += ' AND subtopic = ?'
                params.append(subtopic)
            
            if limit:
                query += f' LIMIT {limit}'
            
            cursor = conn.execute(query, params)
            questions = []
            
            for row in cursor.fetchall():
                question = pickle.loads(row['data'])
                questions.append(question)
            
            return questions
            
        except Exception as e:
            logger.error(f"Error retrieving questions: {e}")
            return []

    def record_attempt(self, attempt: AttemptRecord) -> bool:
        """Record attempt in database"""
        try:
            with db_lock:
                conn = self.get_connection()
                
                conn.execute('''
                    INSERT INTO attempts 
                    (id, student_id, question_id, subject, assessment, timestamp, 
                     correct, time_taken, confidence_level)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    attempt.id, attempt.student_id, attempt.question_id, 
                    attempt.subject, attempt.assessment, attempt.timestamp,
                    attempt.correct, attempt.time_taken, attempt.confidence_level
                ))
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error recording attempt: {e}")
            return False

# ------------------------------------------------------------------------------
# Enhanced Question Loader with Multi-threading
# ------------------------------------------------------------------------------

class QuestionLoader:
    """High-performance question loader with caching and parallel processing"""
    
    def __init__(self, datasets_path: str = CONFIG['DATASETS_PATH']):
        self.datasets_path = Path(datasets_path)
        self.cache_path = Path(CONFIG['CACHE_PATH'])
        self.db = DatabaseManager()
        
    def discover_datasets(self) -> Dict[Tuple[str, str], Path]:
        """Discover all dataset files"""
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
        """Load questions from a single dataset file"""
        try:
            cache_file = self.cache_path / f"{file_path.stem}_processed.pkl"
            
            # Check if cached version exists and is newer
            if cache_file.exists() and cache_file.stat().st_mtime > file_path.stat().st_mtime:
                try:
                    with open(cache_file, 'rb') as f:
                        questions = pickle.load(f)
                    logger.info(f"Loaded {len(questions)} questions from cache: {file_path.name}")
                    return questions[:max_questions] if max_questions else questions
                except Exception as e:
                    logger.warning(f"Cache file corrupted, reloading: {e}")
            
            # Load and process questions
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            questions = []
            seen_hashes = set()
            
            for item in raw_data:
                try:
                    question = QuestionData.from_json(item)
                    
                    # Deduplicate by hash
                    if question.question_hash not in seen_hashes:
                        questions.append(question)
                        seen_hashes.add(question.question_hash)
                    
                    if max_questions and len(questions) >= max_questions:
                        break
                        
                except Exception as e:
                    logger.warning(f"Error processing question in {file_path.name}: {e}")
                    continue
            
            # Cache processed questions
            try:
                with open(cache_file, 'wb') as f:
                    pickle.dump(questions, f)
            except Exception as e:
                logger.warning(f"Could not cache questions: {e}")
            
            logger.info(f"Loaded {len(questions)} questions from: {file_path.name}")
            return questions
            
        except Exception as e:
            logger.error(f"Error loading dataset {file_path}: {e}")
            return []

    def load_all_datasets(self, max_questions_per_file: int = None, 
                         parallel: bool = True) -> Dict[Tuple[str, str], List[QuestionData]]:
        """Load all datasets with optional parallel processing"""
        datasets = self.discover_datasets()
        all_questions = {}
        
        if not datasets:
            return all_questions
        
        if parallel and len(datasets) > 1:
            # Parallel loading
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
                            # Bulk insert to database
                            self.db.bulk_insert_questions(questions)
                    except Exception as e:
                        logger.error(f"Error loading dataset {key}: {e}")
        else:
            # Sequential loading
            for key, path in datasets.items():
                questions = self.load_dataset_file(path, max_questions_per_file)
                if questions:
                    all_questions[key] = questions
                    self.db.bulk_insert_questions(questions)
        
        total_questions = sum(len(q_list) for q_list in all_questions.values())
        logger.info(f"Loaded total of {total_questions} questions across {len(all_questions)} datasets")
        
        return all_questions

# ------------------------------------------------------------------------------
# Optimized Similarity Engine
# ------------------------------------------------------------------------------

class SimilarityEngine:
    """Efficient question similarity computation with caching"""
    
    def __init__(self, cache_size: int = CONFIG['SIMILARITY_CACHE_SIZE']):
        self.cache_size = cache_size
        self.vectorizers = {}
        self.similarity_cache = {}
        self.cache_lock = threading.Lock()

    @lru_cache(maxsize=100)
    def get_vectorizer(self, subject: str, assessment: str) -> TfidfVectorizer:
        """Get or create vectorizer for subject-assessment combination"""
        key = (subject, assessment)
        if key not in self.vectorizers:
            self.vectorizers[key] = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2)
            )
        return self.vectorizers[key]

    def compute_similarities(self, questions: List[QuestionData], 
                           target_questions: List[QuestionData] = None) -> np.ndarray:
        """Compute similarity matrix efficiently"""
        if not questions:
            return np.array([])
        
        # Create cache key
        question_ids = sorted([q.question_id for q in questions])
        cache_key = hashlib.md5(''.join(question_ids).encode()).hexdigest()
        
        with self.cache_lock:
            if cache_key in self.similarity_cache:
                return self.similarity_cache[cache_key]
        
        # Group questions by subject and assessment
        grouped = defaultdict(list)
        for q in questions:
            grouped[(q.subject, q.assessment)].append(q)
        
        # Compute similarities for each group
        all_similarities = []
        
        for (subject, assessment), group_questions in grouped.items():
            try:
                # Extract text features
                texts = [f"{q.question} {q.topic} {q.subtopic}" for q in group_questions]
                
                # Get vectorizer and compute similarities
                vectorizer = self.get_vectorizer(subject, assessment)
                
                if not hasattr(vectorizer, 'vocabulary_') or not vectorizer.vocabulary_:
                    # Fit vectorizer if not already fitted
                    tfidf_matrix = vectorizer.fit_transform(texts)
                else:
                    tfidf_matrix = vectorizer.transform(texts)
                
                similarities = cosine_similarity(tfidf_matrix)
                all_similarities.append(similarities)
                
            except Exception as e:
                logger.warning(f"Error computing similarities for {subject}-{assessment}: {e}")
                # Fallback to identity matrix
                n = len(group_questions)
                all_similarities.append(np.eye(n))
        
        # Combine similarities (block diagonal structure)
        if all_similarities:
            final_similarities = np.block_diag(*all_similarities)
        else:
            final_similarities = np.eye(len(questions))
        
        # Cache result
        with self.cache_lock:
            if len(self.similarity_cache) >= self.cache_size:
                # Remove oldest entry
                oldest_key = next(iter(self.similarity_cache))
                del self.similarity_cache[oldest_key]
            
            self.similarity_cache[cache_key] = final_similarities
        
        return final_similarities

# ------------------------------------------------------------------------------
# Enhanced Adaptive AI Analyzer
# ------------------------------------------------------------------------------

class AdaptiveAIAnalyser:
    """Main analyzer with performance optimizations"""
    
    def __init__(self):
        self.db = DatabaseManager()
        self.loader = QuestionLoader()
        self.similarity_engine = SimilarityEngine()
        self.sampling = SubjectThompsonSampling()
        
        # Load datasets and populate database
        self.datasets = self.loader.load_all_datasets(max_questions_per_file=5000)
        
        # Create subject and assessment mappings
        self.available_subjects = set()
        self.available_assessments = set()
        self.subject_assessments = defaultdict(set)
        
        for (subject, assessment) in self.datasets.keys():
            self.available_subjects.add(subject)
            self.available_assessments.add(assessment)
            self.subject_assessments[subject].add(assessment)
        
        logger.info(f"Initialized with {len(self.available_subjects)} subjects, "
                   f"{len(self.available_assessments)} assessments")

    def get_available_subjects(self) -> List[str]:
        """Get available subjects"""
        return sorted(list(self.available_subjects))

    def get_available_assessments(self, subject: str = None) -> List[str]:
        """Get available assessments, optionally filtered by subject"""
        if subject:
            return sorted(list(self.subject_assessments.get(subject, set())))
        return sorted(list(self.available_assessments))

    def get_subject_topics(self, subject: str, assessment: str) -> List[str]:
        """Get topics for subject-assessment combination"""
        questions = self.db.get_questions_by_criteria(subject, assessment)
        topics = set(q.topic for q in questions)
        return sorted(list(topics))

    def register_student(self, student_id: str, preferred_subjects: List[str] = None, 
                        preferred_assessments: List[str] = None) -> bool:
        """Register student with preferences"""
        try:
            existing_student = self.db.get_student(student_id)
            if existing_student:
                return True
            
            from dataclasses import dataclass, field
            from typing import Dict, List
            
            @dataclass
            class Student:
                id: str
                performance_history: List = field(default_factory=list)
                subject_stats: Dict = field(default_factory=dict)
                topic_stats: Dict = field(default_factory=dict)
                subject_abilities: Dict = field(default_factory=dict)
                active_rooms: List = field(default_factory=list)
                preferred_subjects: List = field(default_factory=list)
                preferred_assessments: List = field(default_factory=list)
                created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
            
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
        """Select questions using adaptive algorithm"""
        try:
            # Get student data
            student = self.db.get_student(student_id)
            if not student:
                logger.warning(f"Student {student_id} not found")
                return []
            
            # Get available questions
            questions = self.db.get_questions_by_criteria(
                subject=subject, 
                assessment=assessment, 
                topic=topic,
                limit=min(CONFIG['MAX_QUESTIONS_IN_MEMORY'], batch_size * 10)
            )
            
            if not questions:
                return []
            
            # Score questions using Thompson sampling and difficulty matching
            scored_questions = []
            student_ability = student.subject_abilities.get(f"{subject}_{assessment}", 0.5)
            
            for question in questions:
                # Ability-difficulty matching
                difficulty_match = 1.0 - abs(question.difficulty - student_ability)
                
                # Thompson sampling score (placeholder - implement actual bandit logic)
                exploration_score = random.random()  # Replace with actual bandit sampling
                
                # Combine scores
                final_score = 0.7 * difficulty_match + 0.3 * exploration_score
                scored_questions.append((question, final_score))
            
            # Sort and select top questions
            scored_questions.sort(key=lambda x: x[1], reverse=True)
            selected = [q for q, _ in scored_questions[:batch_size]]
            
            logger.info(f"Selected {len(selected)} questions for {student_id}")
            return selected
            
        except Exception as e:
            logger.error(f"Error selecting questions: {e}")
            return []

    def record_attempt(self, student_id: str, question_id: str, correct: bool,
                      time_taken: int, confidence_level: int) -> bool:
        """Record attempt with performance updates"""
        try:
            # Create attempt record
            attempt = AttemptRecord(
                id=f"att_{int(time.time() * 1000)}_{student_id}",
                student_id=student_id,
                question_id=question_id,
                timestamp=datetime.now(timezone.utc),
                correct=correct,
                time_taken=time_taken,
                difficulty=0.5,  # Get from question
                subject="",      # Get from question
                topic="",        # Get from question
                subtopic="",     # Get from question
                confidence_level=confidence_level,
                assessment=""    # Get from question
            )
            
            # Record in database
            success = self.db.record_attempt(attempt)
            
            if success:
                # Update student statistics (implement async for better performance)
                self._update_student_stats_async(student_id, attempt)
            
            return success
            
        except Exception as e:
            logger.error(f"Error recording attempt: {e}")
            return False

    def _update_student_stats_async(self, student_id: str, attempt: AttemptRecord):
        """Asynchronously update student statistics"""
        # This could be implemented with a task queue for better performance
        # For now, implement basic stats update
        try:
            student = self.db.get_student(student_id)
            if student:
                student.performance_history.append(attempt)
                
                # Update subject ability
                key = f"{attempt.subject}_{attempt.assessment}"
                current_ability = student.subject_abilities.get(key, 0.5)
                
                # Simple ability update (replace with more sophisticated model)
                lr = 0.1
                if attempt.correct:
                    new_ability = current_ability + lr * (attempt.difficulty - current_ability)
                else:
                    new_ability = current_ability - lr * (attempt.difficulty - current_ability)
                
                student.subject_abilities[key] = max(0.0, min(1.0, new_ability))
                
                # Save updated student
                self.db.save_student(student)
                
        except Exception as e:
            logger.error(f"Error updating student stats: {e}")

    def get_performance_analytics(self, student_id: str, subject: str = None, 
                                assessment: str = None) -> Dict:
        """Get comprehensive performance analytics"""
        try:
            student = self.db.get_student(student_id)
            if not student:
                return {}
            
            # Filter attempts based on criteria
            attempts = student.performance_history
            if subject:
                attempts = [a for a in attempts if a.subject == subject]
            if assessment:
                attempts = [a for a in attempts if a.assessment == assessment]
            
            if not attempts:
                return {"message": "No performance data available"}
            
            # Compute analytics
            total_attempts = len(attempts)
            correct_attempts = sum(1 for a in attempts if a.correct)
            accuracy = correct_attempts / total_attempts
            
            # Time analytics
            avg_time = np.mean([a.time_taken for a in attempts])
            
            # Difficulty progression
            difficulties = [a.difficulty for a in attempts]
            avg_difficulty = np.mean(difficulties)
            
            # Recent performance (last 20 attempts)
            recent_attempts = attempts[-20:]
            recent_accuracy = sum(1 for a in recent_attempts if a.correct) / len(recent_attempts)
            
            # Subject breakdown
            subject_breakdown = defaultdict(lambda: {"attempts": 0, "correct": 0})
            for attempt in attempts:
                key = f"{attempt.subject}_{attempt.assessment}"
                subject_breakdown[key]["attempts"] += 1
                if attempt.correct:
                    subject_breakdown[key]["correct"] += 1
            
            # Calculate accuracy for each subject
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
        """Generate personalized learning recommendations"""
        try:
            analytics = self.get_performance_analytics(student_id, subject, assessment)
            recommendations = []
            
            if not analytics or "message" in analytics:
                recommendations.append("🎯 Start practicing to get personalized recommendations!")
                return recommendations
            
            accuracy = analytics["overall_accuracy"]
            recent_accuracy = analytics["recent_accuracy"]
            avg_time = analytics["average_time"]
            
            # Accuracy-based recommendations
            if accuracy < 0.5:
                recommendations.append("📚 Focus on fundamental concepts - try easier questions first")
            elif accuracy > 0.85:
                recommendations.append("🚀 Excellent progress! Challenge yourself with harder questions")
            
            # Time-based recommendations
            if avg_time > 120:  # 2 minutes
                recommendations.append("⏱️ Work on speed - try timed practice sessions")
            elif avg_time < 30:  # 30 seconds
                recommendations.append("🤔 Take more time to think through problems carefully")
            
            # Trend-based recommendations
            if analytics["performance_trend"] == "declining":
                recommendations.append("📈 Review recent mistakes and focus on weak areas")
            elif analytics["performance_trend"] == "improving":
                recommendations.append("🎉 Great improvement! Keep up the momentum")
            
            # Subject-specific recommendations
            subject_breakdown = analytics.get("subject_breakdown", {})
            if subject_breakdown:
                weak_areas = [k for k, v in subject_breakdown.items() if v["accuracy"] < 0.6 and v["attempts"] >= 5]
                strong_areas = [k for k, v in subject_breakdown.items() if v["accuracy"] > 0.8 and v["attempts"] >= 5]
                
                if weak_areas:
                    subjects = [area.split('_')[0] for area in weak_areas[:2]]
                    recommendations.append(f"🎯 Focus on: {', '.join(subjects)}")
                
                if strong_areas and len(recommendations) < 3:
                    recommendations.append("🗺️ Explore new topics in your strong subjects")
            
            return recommendations[:5]  # Limit to top 5
            
        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
            return ["Unable to generate recommendations at this time."]


class SubjectThompsonSampling:
    """Optimized Thompson Sampling for multi-armed bandit problem"""
    
    def __init__(self):
        self.bandits = defaultdict(lambda: {"alpha": 1.0, "beta": 1.0, "samples": []})
        self.lock = threading.Lock()

    def sample(self, bandit_key: str) -> float:
        """Sample from beta distribution for given bandit"""
        try:
            with self.lock:
                bandit = self.bandits[bandit_key]
                sample = np.random.beta(bandit["alpha"], bandit["beta"])
                bandit["samples"].append(sample)
                
                # Keep only recent samples for memory efficiency
                if len(bandit["samples"]) > 100:
                    bandit["samples"] = bandit["samples"][-100:]
                
                return sample
        except Exception as e:
            logger.warning(f"Error sampling bandit {bandit_key}: {e}")
            return 0.5

    def update(self, bandit_key: str, reward: float):
        """Update bandit parameters based on reward"""
        try:
            with self.lock:
                bandit = self.bandits[bandit_key]
                bandit["alpha"] += reward
                bandit["beta"] += (1.0 - reward)
        except Exception as e:
            logger.warning(f"Error updating bandit {bandit_key}: {e}")


# ------------------------------------------------------------------------------
# Enhanced Interactive Interface
# ------------------------------------------------------------------------------

class InteractiveInterface:
    """Enhanced user interface with better error handling and performance"""
    
    def __init__(self):
        self.analyzer = AdaptiveAIAnalyser()
        self.current_student = None
        self.session_stats = defaultdict(int)

    def display_welcome(self):
        """Display welcome message with system info"""
        print("\n" + "="*70)
        print("🎓 ENHANCED ADAPTIVE LEARNING SYSTEM")
        print("="*70)
        print(f"📊 Available Subjects: {len(self.analyzer.available_subjects)}")
        print(f"📝 Available Assessments: {len(self.analyzer.available_assessments)}")
        print(f"💾 Database: {CONFIG['DATABASE_PATH']}")
        print("="*70)

    def get_student_login(self) -> Optional[str]:
        """Handle student login/registration"""
        while True:
            try:
                student_id = input("\n👤 Enter your Student ID: ").strip()
                if not student_id:
                    print("❌ Student ID cannot be empty")
                    continue
                
                # Check if student exists
                existing = self.analyzer.db.get_student(student_id)
                if existing:
                    print(f"✅ Welcome back, {student_id}!")
                    self.current_student = student_id
                    return student_id
                
                # Register new student
                print(f"🆕 New student detected: {student_id}")
                
                # Get preferences
                subjects = self.analyzer.get_available_subjects()
                assessments = self.analyzer.get_available_assessments()
                
                print(f"\nAvailable subjects: {', '.join(subjects)}")
                preferred_subjects = input("Enter preferred subjects (comma-separated, or press Enter for all): ").strip()
                
                print(f"\nAvailable assessments: {', '.join(assessments)}")
                preferred_assessments = input("Enter preferred assessments (comma-separated, or press Enter for all): ").strip()
                
                # Parse preferences
                pref_subjects = [s.strip().lower() for s in preferred_subjects.split(',')] if preferred_subjects else subjects
                pref_assessments = [a.strip().upper() for a in preferred_assessments.split(',')] if preferred_assessments else assessments
                
                # Register student
                success = self.analyzer.register_student(
                    student_id, 
                    preferred_subjects=pref_subjects,
                    preferred_assessments=pref_assessments
                )
                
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
        """Interactive subject and assessment selection"""
        try:
            subjects = self.analyzer.get_available_subjects()
            print(f"\n📚 Available Subjects ({len(subjects)}):")
            for i, subject in enumerate(subjects, 1):
                assessments = self.analyzer.get_available_assessments(subject)
                print(f"  {i}. {subject.title()} ({len(assessments)} assessments)")
            
            while True:
                try:
                    choice = input(f"\nSelect subject (1-{len(subjects)}) or type name: ").strip()
                    
                    # Try numeric selection
                    if choice.isdigit():
                        idx = int(choice) - 1
                        if 0 <= idx < len(subjects):
                            selected_subject = subjects[idx]
                        else:
                            print("❌ Invalid selection")
                            continue
                    else:
                        # Try name matching
                        matches = [s for s in subjects if choice.lower() in s.lower()]
                        if len(matches) == 1:
                            selected_subject = matches[0]
                        elif len(matches) > 1:
                            print(f"❌ Ambiguous selection. Matches: {', '.join(matches)}")
                            continue
                        else:
                            print("❌ Subject not found")
                            continue
                    
                    # Select assessment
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
                            
                except ValueError:
                    print("❌ Invalid input")
                    
        except Exception as e:
            logger.error(f"Error in subject/assessment selection: {e}")
            return None

    def conduct_learning_session(self, subject: str, assessment: str, batch_size: int = 10):
        """Conduct an interactive learning session"""
        try:
            print(f"\n🎯 Starting Learning Session: {subject.title()} - {assessment}")
            print("="*50)
            
            session_correct = 0
            session_total = 0
            start_time = time.time()
            
            while True:
                # Get questions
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
                        
                        # Display options
                        if question.options:
                            print("\nOptions:")
                            for key, value in question.options.items():
                                print(f"  {key}: {value}")
                            
                            # Get answer
                            while True:
                                answer = input(f"\nYour answer ({'/'.join(question.options.keys())}): ").strip().upper()
                                if answer in question.options:
                                    break
                                print("❌ Invalid option. Please try again.")
                        else:
                            answer = input("\nYour answer: ").strip()
                        
                        # Get confidence
                        while True:
                            try:
                                confidence = int(input("Confidence level (1-5): "))
                                if 1 <= confidence <= 5:
                                    break
                                print("❌ Please enter 1-5")
                            except ValueError:
                                print("❌ Please enter a number")
                        
                        # Check answer
                        correct = (answer == question.correct)
                        session_correct += int(correct)
                        session_total += 1
                        
                        # Record attempt
                        time_taken = random.randint(30, 180)  # Simulated for demo
                        self.analyzer.record_attempt(
                            self.current_student, question.question_id, 
                            correct, time_taken, confidence
                        )
                        
                        # Provide feedback
                        if correct:
                            print("✅ Correct! Well done!")
                        else:
                            print(f"❌ Incorrect. The correct answer is: {question.correct}")
                        
                        # Show running accuracy
                        accuracy = session_correct / session_total
                        print(f"📊 Session Accuracy: {accuracy:.1%} ({session_correct}/{session_total})")
                        
                    except KeyboardInterrupt:
                        print("\n⚠️ Session interrupted")
                        return
                    except Exception as e:
                        print(f"⚠️ Error with question: {e}")
                        continue
                
                # Session summary
                elapsed_time = time.time() - start_time
                print(f"\n📊 Batch Summary:")
                print(f"   Accuracy: {session_correct/session_total:.1%}")
                print(f"   Time Elapsed: {elapsed_time/60:.1f} minutes")
                print(f"   Questions Completed: {session_total}")
                
                # Continue?
                if input("\nContinue with next batch? (y/n): ").lower() != 'y':
                    break
                    
        except Exception as e:
            logger.error(f"Error in learning session: {e}")
            print(f"❌ Session error: {e}")

    def show_performance_dashboard(self):
        """Display comprehensive performance dashboard"""
        try:
            if not self.current_student:
                print("❌ No student logged in")
                return
            
            print(f"\n📊 Performance Dashboard for {self.current_student}")
            print("="*60)
            
            # Overall analytics
            overall_analytics = self.analyzer.get_performance_analytics(self.current_student)
            
            if not overall_analytics or "message" in overall_analytics:
                print("📝 No performance data available yet. Start practicing!")
                return
            
            # Overall stats
            print(f"🎯 Overall Performance:")
            print(f"   Total Attempts: {overall_analytics['total_attempts']}")
            print(f"   Overall Accuracy: {overall_analytics['overall_accuracy']:.1%}")
            print(f"   Recent Accuracy: {overall_analytics['recent_accuracy']:.1%}")
            print(f"   Average Time: {overall_analytics['average_time']:.1f} seconds")
            print(f"   Trend: {overall_analytics['performance_trend'].title()}")
            
            # Subject breakdown
            subject_breakdown = overall_analytics.get('subject_breakdown', {})
            if subject_breakdown:
                print(f"\n📚 Subject Performance:")
                for subject_assess, stats in subject_breakdown.items():
                    subject, assessment = subject_assess.split('_', 1)
                    accuracy = stats['accuracy']
                    attempts = stats['attempts']
                    print(f"   {subject.title()} ({assessment}): {accuracy:.1%} ({attempts} attempts)")
            
            # Recommendations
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
        """Display and handle main menu"""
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
                                batch_size = min(int(custom_batch), 50)  # Max 50 questions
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
                    break
                
                else:
                    print("❌ Invalid choice. Please select 1-5.")
                    
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                logger.error(f"Menu error: {e}")
                print(f"❌ An error occurred: {e}")

    def run(self):
        """Run the interactive interface"""
        try:
            self.display_welcome()
            
            # Student login
            student_id = self.get_student_login()
            if not student_id:
                return
            
            # Main menu loop
            self.main_menu()
            
        except Exception as e:
            logger.error(f"Critical error: {e}")
            print(f"❌ Critical error: {e}")


# ------------------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------------------

def main():
    """Main execution function"""
    try:
        # Initialize and run the interface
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