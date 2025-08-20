import json 
import os 
import random 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from scipy.stats import beta as beta_dist 
from sklearn.metrics.pairwise import cosine_similarity 
from dataclasses import dataclass, field 
# Updated import for timezone-aware datetime
from datetime import datetime, timezone 
from typing import Dict, List, Optional, Union, Tuple 
import pandas as pd 
import warnings 
from collections import defaultdict
import threading
import copy

from visual import plot_subject_bandit_posteriors, plot_subject_learning_performance, plot_subject_learning_rooms, plot_subject_progress_dashboard, plot_subject_topic_breakdown, print_performance_summary 

warnings.filterwarnings('ignore')

# Set style for better plots 
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Thread lock for database operations
db_lock = threading.Lock()

# ------------------------------------------------------------------------------
# Core Classes (Enhanced with Subject Focus)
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

    @classmethod
    def from_json(cls, raw: Dict[str, Union[str, float]]) -> "QuestionData":
        return cls(
            question_id=str(raw.get("id", f"Q_{random.randint(1, 1_000_000)}")),
            question=raw["question"],
            question_type=raw.get("question_type", "multiple_choice"),
            subject=raw.get("subject", "algebra"),
            topic=raw.get("topic", "misc"),
            subtopic=raw.get("subtopic", raw.get("topic", "misc")),
            difficulty=float(raw.get("difficulty", 0.5)),
            options=raw.get("options", {}),
            correct=raw.get("correct", "A"),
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
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass
class TopicStats:
    id: str
    student_id: str
    subject: str
    topic: str
    assessement: str 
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
class SubtopicStats:
    id: str
    student_id: str
    subject: str
    topic: str
    assessement: str 
    subtopic: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    consecutive_correct: int = 0
    consecutive_incorrect: int = 0
    mastery_level: float = 0.0
    priority_score: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class LearningRoom:
    id: str
    student_id: str
    name: str
    subject: str
    topic: Optional[str] = None
    subtopic: Optional[str] = None
    focus_mode: str = "subject"  # "subject", "topic", "subtopic"
    questions_attempted: int = 0
    accuracy_rate: float = 0.0
    session_start: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_activity: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    active: bool = True

@dataclass
class Bandit:
    user_id: str
    bandit_key: str
    alpha: float = float(1.0)
    beta: float = float(1.0)
    history: List[Tuple[float, float]] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass
class Student:
    id: str
    performance_history: List[AttemptRecord] = field(default_factory=list)
    subject_stats: Dict[str, SubjectStats] = field(default_factory=dict)
    topic_stats: Dict[Tuple[str, str], TopicStats] = field(default_factory=dict)  # (subject, topic)
    subtopic_stats: Dict[Tuple[str, str, str], SubtopicStats] = field(default_factory=dict)  # (subject, topic, subtopic)
    subject_abilities: Dict[str, float] = field(default_factory=dict)
    ability_history: Dict[str, List[float]] = field(default_factory=dict)
    active_rooms: List[str] = field(default_factory=list)
    preferred_subjects: List[str] = field(default_factory=list)

    # Student-specific Thompson Sampling bandits
    subject_bandits: Dict[str, Bandit] = field(default_factory=dict)
    topic_bandits: Dict[Tuple[str, str], Bandit] = field(default_factory=dict)
    subtopic_bandits: Dict[Tuple[str, str, str], Bandit] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SubjectThompsonSampling:
    """Thompson Sampling tailored for specific subjects"""
    def __init__(self, subjects: List[str]):
        self.subjects = subjects
    
    def sample(self, student: Student, key: Union[str, Tuple[str, str], Tuple[str, str, str]]) -> float:
        """Sample from the appropriate bandit based on key type"""
        try:
            if isinstance(key, str):
                # Subject-level bandit
                bandit = student.subject_bandits.get(key)
                if not bandit:
                    return 0.5  # Default sample if bandit doesn't exist
                return np.random.beta(bandit.alpha, bandit.beta)
            
            elif isinstance(key, tuple) and len(key) == 2:
                # Topic-level bandit
                bandit = student.topic_bandits.get(key)
                if not bandit:
                    return 0.5
                return np.random.beta(bandit.alpha, bandit.beta)
            
            elif isinstance(key, tuple) and len(key) == 3:
                # Subtopic-level bandit
                bandit = student.subtopic_bandits.get(key)
                if not bandit:
                    return 0.5
                return np.random.beta(bandit.alpha, bandit.beta)
            
            else:
                return 0.5
                
        except Exception as e:
            print(f"Warning: Error sampling bandit for key {key}: {e}")
            return 0.5

    def update(self, student: Student, key: Union[str, Tuple[str, str], Tuple[str, str, str]], reward: float):
        """Update the appropriate bandit with a new reward"""
        try:
            if isinstance(key, str):
                # Subject-level bandit
                if key not in student.subject_bandits:
                    student.subject_bandits[key] = Bandit(user_id=student.id, bandit_key=f"subject_{key}")
                
                bandit = student.subject_bandits[key]
                bandit.alpha += reward
                bandit.beta += (1.0 - reward)
                bandit.history.append((bandit.alpha, bandit.beta))
                
            elif isinstance(key, tuple) and len(key) == 2:
                # Topic-level bandit
                if key not in student.topic_bandits:
                    student.topic_bandits[key] = Bandit(user_id=student.id, bandit_key=f"topic_{key[0]}_{key[1]}")
                
                bandit = student.topic_bandits[key]
                bandit.alpha += reward
                bandit.beta += (1.0 - reward)
                bandit.history.append((bandit.alpha, bandit.beta))
                
            elif isinstance(key, tuple) and len(key) == 3:
                # Subtopic-level bandit
                if key not in student.subtopic_bandits:
                    student.subtopic_bandits[key] = Bandit(user_id=student.id, bandit_key=f"subtopic_{key[0]}_{key[1]}_{key[2]}")
                
                bandit = student.subtopic_bandits[key]
                bandit.alpha += reward
                bandit.beta += (1.0 - reward)
                bandit.history.append((bandit.alpha, bandit.beta))
        
        except Exception as e:
            print(f"Warning: Error updating bandit for key {key}: {e}")

#  database with thread safety
students: Dict[str, Student] = {}
learning_rooms: Dict[str, LearningRoom] = {}


class DatabaseManager:
    """Thread-safe database manager for student and room data"""
    
    @staticmethod
    def get_student(student_id: str) -> Optional[Student]:
        """Safely get a student from the database"""
        with db_lock:
            return copy.deepcopy(students.get(student_id))
    
    @staticmethod
    def update_student(student: Student) -> None:
        """Safely update a student in the database"""
        with db_lock:
            students[student.id] = copy.deepcopy(student)
    
    @staticmethod
    def get_room(room_id: str) -> Optional[LearningRoom]:
        """Safely get a room from the database"""
        with db_lock:
            return copy.deepcopy(learning_rooms.get(room_id))
    
    @staticmethod
    def update_room(room: LearningRoom) -> None:
        """Safely update a room in the database"""
        with db_lock:
            learning_rooms[room.id] = copy.deepcopy(room)
    
    @staticmethod
    def student_exists(student_id: str) -> bool:
        """Check if a student exists in the database"""
        with db_lock:
            return student_id in students
    
    @staticmethod
    def room_exists(room_id: str) -> bool:
        """Check if a room exists in the database"""
        with db_lock:
            return room_id in learning_rooms


class AdaptiveAIAnalyser:
    def __init__(self, questions: List[QuestionData]):
        # Initialize core data structures
        self.questions = {q.question_id: q for q in questions}
        self.db = DatabaseManager()
        
        # Initialize subject-specific data structures
        self.available_subjects = set()
        self.subject_topics = defaultdict(set)
        self.topic_subtopics = defaultdict(set)

        # Question similarity matrix 
        self.question_vectors = self._compute_question_vectors(questions)
        self.similarity_matrix = cosine_similarity(self.question_vectors)

        # Process questions 
        for q in questions: 
            self.available_subjects.add(q.subject)
            self.subject_topics[q.subject].add(q.topic)
            self.topic_subtopics[(q.subject, q.topic)].add(q.subtopic)
        
        self.sampling = SubjectThompsonSampling(list(self.available_subjects))
    
    def _compute_question_vectors(self, questions: List[QuestionData]) -> np.ndarray:
        """Compute feature vectors for questions"""
        n_questions = len(questions)
        vectors = np.zeros((n_questions, 4))  # [difficulty, subject_id, topic_id, sub_topic]

        # Create mappings for categorical features 
        subjects = {s: i for i, s in enumerate(set(q.subject for q in questions))}
        topics = {t: i for i, t in enumerate(set(q.topic for q in questions))}
        subtopics = {st: i for i, st in enumerate(set(q.subtopic for q in questions))}

        for i, q in enumerate(questions):
            vectors[i] = [ 
                q.difficulty, 
                subjects[q.subject] / len(subjects), 
                topics[q.topic] / len(topics), 
                subtopics[q.subtopic] / len(subtopics)
            ]

        return vectors

    def register_student(self, student_id: str, preferred_subjects: List[str] = None) -> bool:
        """Register a new student with optional preferred subjects - returns True if successful"""
        try:
            if self.db.student_exists(student_id):
                return True  # Student already exists
            
            student = Student(id=student_id)
            
            # Initialize preferred subjects or all subjects
            subjects_to_init = preferred_subjects if preferred_subjects else list(self.available_subjects)
            
            for subject in subjects_to_init:
                if subject in self.available_subjects:
                    student.subject_abilities[subject] = 0.5 
                    student.ability_history[subject] = [0.5]
                    # Initialize bandit
                    student.subject_bandits[subject] = Bandit(
                        user_id=student_id, 
                        bandit_key=f"subject_{subject}"
                    )
            
            if preferred_subjects:
                student.preferred_subjects = [s for s in preferred_subjects if s in self.available_subjects]
            
            self.db.update_student(student)
            return True
            
        except Exception as e:
            print(f"Error registering student {student_id}: {e}")
            return False

    def ensure_student_exists(self, student_id: str) -> bool:
        """Ensure student exists, create if not"""
        if not self.db.student_exists(student_id):
            return self.register_student(student_id)
        return True

    def create_room(self, student_id: str, subject: str, topic: str = None, subtopic: str = None, room_name: str = None) -> Optional[str]:
        """Create a learning room focused on specific subject/topic/subtopic"""
        try:
            if not self.ensure_student_exists(student_id):
                print(f"Error: Could not register student {student_id}")
                return None
            
            if subject not in self.available_subjects:
                print(f"Error: Subject '{subject}' not available")
                return None
            
            # Determine focus mode
            if subtopic: 
                focus_mode = "subtopic"
                room_name = room_name or f"{subject}-{topic}-{subtopic} Focus"
            elif topic:
                focus_mode = "topic"
                room_name = room_name or f"{subject}-{topic} Mastery"
            else:
                focus_mode = "subject"
                room_name = room_name or f"{subject} Learning"

            # Create room ID
            room_id = f"room_{len(learning_rooms) + 1}_{student_id}_{subject}_{random.randint(100, 999)}"

            room = LearningRoom(
                id=room_id, 
                student_id=student_id, 
                name=room_name, 
                subject=subject, 
                topic=topic, 
                subtopic=subtopic, 
                focus_mode=focus_mode, 
            )

            self.db.update_room(room)
            
            # Update student's active rooms
            student = self.db.get_student(student_id)
            if student:
                student.active_rooms.append(room_id)
                self.db.update_student(student)

            print(f"Created learning room: '{room_name}' (ID: {room_id})")
            print(f"Focus: {focus_mode.title()}-level learning")
            if subtopic:
                print(f"Subtopic: {subtopic}")

            return room_id
            
        except Exception as e:
            print(f"Error creating room: {e}")
            return None

    def get_available_subjects(self) -> List[str]:
        """Get list of available subjects"""
        return sorted(list(self.available_subjects))
    
    def get_subject_topics(self, subject: str) -> List[str]:
        """Get list of topics for a given subject"""
        return sorted(list(self.subject_topics.get(subject, set())))
    
    def get_topic_subtopics(self, subject: str, topic: str) -> List[str]:
        """Get list of subtopics for a given subject and topic"""
        return sorted(list(self.topic_subtopics.get((subject, topic), set())))

    def select_batch_by_subject(self, student_id: str, subject: str, batch_size: int = 10, room_id: str = None) -> List[QuestionData]:
        """Select questions using Thompson Sampling and similarity"""
        try:
            if not self.ensure_student_exists(student_id):
                return []
            
            student = self.db.get_student(student_id)
            if not student:
                return []
            
            # Get available questions for subject/room 
            available_questions = [q for q in self.questions.values() if q.subject == subject]
            
            if room_id and self.db.room_exists(room_id):
                room = self.db.get_room(room_id)
                if room and room.topic:
                    available_questions = [q for q in available_questions if q.topic == room.topic]
                if room and room.subtopic:
                    available_questions = [q for q in available_questions if q.subtopic == room.subtopic]
            
            if not available_questions:
                return []
            
            # Score questions using student's personal bandits
            scored_questions = []
            recent_questions = []
            if student.performance_history:
                recent_questions = [ 
                    self.questions[r.question_id] for r in student.performance_history[-5:]
                    if r.question_id in self.questions
                ] 
            
            for q in available_questions:
                try:
                    # Base score from student's Thompson Sampling bandits 
                    base_score = self._compute_student_question_score(student, q)

                    # Similarity adjustment 
                    similarity_score = 0 
                    if recent_questions: 
                        # Find question indices safely
                        question_keys = list(self.questions.keys())
                        if q.question_id in question_keys:
                            q_idx = question_keys.index(q.question_id)
                            recent_indices = []
                            for rq in recent_questions:
                                if rq.question_id in question_keys:
                                    recent_indices.append(question_keys.index(rq.question_id))
                            
                            if recent_indices and q_idx < len(self.similarity_matrix):
                                similarities = self.similarity_matrix[q_idx, recent_indices]
                                similarity_score = np.mean(similarities)
                    
                    # Combine scores 
                    final_score = 0.7 * base_score + 0.3 * (1 - similarity_score)
                    scored_questions.append((q, final_score))
                    
                except Exception as e:
                    print(f"Warning: Error scoring question {q.question_id}: {e}")
                    continue
            
            if not scored_questions:
                return []
            
            # Select questions 
            scored_questions.sort(key=lambda x: x[1], reverse=True)
            top_candidates = scored_questions[:min(len(scored_questions), batch_size * 3)]

            selected = []
            used_ids = set()

            while len(selected) < batch_size and top_candidates:
                try:
                    # Add randomness to selection 
                    weights = np.array([score for _, score in top_candidates])
                    if weights.sum() > 0:
                        weights = weights / weights.sum()
                        idx = np.random.choice(len(top_candidates), p=weights)
                    else:
                        idx = 0
                    
                    question = top_candidates[idx][0]
                    if question.question_id not in used_ids:
                        selected.append(question)
                        used_ids.add(question.question_id)
                    
                    top_candidates.pop(idx)
                    
                except Exception as e:
                    print(f"Warning: Error in question selection: {e}")
                    break
            
            return selected
            
        except Exception as e:
            print(f"Error selecting batch: {e}")
            return []

    def _compute_student_question_score(self, student: Student, question: QuestionData) -> float:
        """Compute selection score for a question using student's personal bandits"""
        try:
            # Ensure bandits exist
            subject_key = question.subject
            topic_key = (question.subject, question.topic)
            subtopic_key = (question.subject, question.topic, question.subtopic)
            
            # Get bandit samples safely
            subject_sample = self.sampling.sample(student, subject_key)
            topic_sample = self.sampling.sample(student, topic_key)
            subtopic_sample = self.sampling.sample(student, subtopic_key)

            # Get relevant stats safely
            subject_stat = student.subject_stats.get(question.subject)
            topic_stat = student.topic_stats.get((question.subject, question.topic))
            subtopic_stat = student.subtopic_stats.get((question.subject, question.topic, question.subtopic))

            # Calculate components 
            ability_match = 1.0 - abs(
                question.difficulty - student.subject_abilities.get(question.subject, 0.5)
            )

            # Mastery need - higher score for less mastered areas 
            mastery_need = 0.0 
            if subtopic_stat:
                mastery_need = max(0, 1.0 - subtopic_stat.mastery_level)
            elif topic_stat:
                mastery_need = max(0, 1.0 - topic_stat.mastery_level)
            else:
                mastery_need = 0.5  # Default for unexplored areas
            
            # Exploration bonus 
            exploration = 1.0 
            if topic_stat:
                exploration *= 1.0 / (1 + np.log1p(topic_stat.total_attempts))
            if subtopic_stat:
                exploration *= 1.0 / (1 + np.log1p(subtopic_stat.total_attempts))
            
            # Combine scores with weights 
            score = (
                0.3 * subject_sample + 
                0.2 * topic_sample + 
                0.2 * subtopic_sample + 
                0.15 * ability_match + 
                0.1 * mastery_need + 
                0.05 * exploration
            )
            
            return float(max(0.0, min(1.0, score)))  # Clamp between 0 and 1
            
        except Exception as e:
            print(f"Warning: Error computing question score: {e}")
            return 0.5  # Default score
    
    def record_attempt(self, student_id: str, question_id: str, correct: bool, time_taken: int, confidence_level: int, room_id: str = None) -> bool:
        """Record an attempt and update student's personal bandits - returns True if successful"""
        try:
            if not self.ensure_student_exists(student_id):
                return False
            
            if question_id not in self.questions:
                print(f"Error: Question {question_id} not found")
                return False
            
            student = self.db.get_student(student_id)
            if not student:
                return False
            
            question = self.questions[question_id]
            
            # Calculate reward 
            speed_factor = min(1.0, 60.0 / max(time_taken, 30))  # Normalize time taken 
            confidence_factor = confidence_level / 5.0
            reward = 0.7 * float(correct) + 0.15 * speed_factor + 0.15 * confidence_factor

            # Update student's personal bandits 
            subject_key = question.subject
            topic_key = (question.subject, question.topic)
            subtopic_key = (question.subject, question.topic, question.subtopic)
            
            self.sampling.update(student, subject_key, reward)
            self.sampling.update(student, topic_key, reward)
            self.sampling.update(student, subtopic_key, reward)

            # Create attempt record 
            attempt = AttemptRecord(
                id=f"att_{len(student.performance_history) + 1}",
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
                room_id=room_id
            )

            student.performance_history.append(attempt)

            # Update subject ability safely
            current_ability = student.subject_abilities.get(question.subject, 0.5)
            subject_attempts = len([a for a in student.performance_history if a.subject == question.subject])
            lr = 0.1 / (1 + subject_attempts * 0.1)

            if correct: 
                new_ability = current_ability + lr * (question.difficulty - current_ability)
            else: 
                new_ability = current_ability - lr * (question.difficulty - current_ability)
            
            student.subject_abilities[question.subject] = float(np.clip(new_ability, 0.0, 1.0))

            # Update stats
            self._update_stats(student, question, correct, time_taken)

            # Update student in database
            self.db.update_student(student)

            # Update room stats if applicable 
            if room_id and self.db.room_exists(room_id):
                room = self.db.get_room(room_id)
                if room:
                    room.questions_attempted += 1
                    room.accuracy_rate = (room.accuracy_rate * (room.questions_attempted - 1) + float(correct)) / room.questions_attempted
                    room.last_activity = datetime.now(timezone.utc)
                    self.db.update_room(room)
            
            return True
            
        except Exception as e:
            print(f"Error recording attempt: {e}")
            return False

    def _update_stats(self, student: Student, question: QuestionData, correct: bool, time_taken: int) -> None:
        """Update student statistics safely"""
        try:
            # Update subject stats
            subject_stat = student.subject_stats.get(question.subject)
            if not subject_stat:
                subject_stat = SubjectStats(
                    id=f"{student.id}_subj_{question.subject}",
                    student_id=student.id,
                    subject=question.subject
                )
            subject_stat = self._update_stat_object(subject_stat, correct, time_taken)
            student.subject_stats[question.subject] = subject_stat

            # Update topic stats
            topic_key = (question.subject, question.topic)
            topic_stat = student.topic_stats.get(topic_key)
            if not topic_stat:
                topic_stat = TopicStats(
                    id=f"{student.id}_top_{question.subject}_{question.topic}", 
                    student_id=student.id, 
                    subject=question.subject, 
                    topic=question.topic
                )
            topic_stat = self._update_stat_object(topic_stat, correct, time_taken)
            student.topic_stats[topic_key] = topic_stat

            # Update subtopic stats 
            subtopic_key = (question.subject, question.topic, question.subtopic)
            subtopic_stat = student.subtopic_stats.get(subtopic_key)
            if not subtopic_stat:
                subtopic_stat = SubtopicStats(
                    id=f"{student.id}_sub_{question.subject}_{question.topic}_{question.subtopic}",
                    student_id=student.id,
                    subject=question.subject,
                    topic=question.topic,
                    subtopic=question.subtopic
                )
            subtopic_stat = self._update_stat_object(subtopic_stat, correct, time_taken)
            student.subtopic_stats[subtopic_key] = subtopic_stat
            
        except Exception as e:
            print(f"Warning: Error updating stats: {e}")

    def _update_stat_object(self, stat_obj, correct: bool, time_taken: int):
        """Generic method to update any stat object"""
        try:
            stat_obj.total_attempts += 1
            stat_obj.correct_answers += int(correct)
            stat_obj.accuracy_rate = stat_obj.correct_answers / stat_obj.total_attempts
            
            # Update average time 
            if hasattr(stat_obj, 'average_time'):
                stat_obj.average_time = ((stat_obj.average_time * (stat_obj.total_attempts - 1) + time_taken) / stat_obj.total_attempts)
            
            # Update consecutive counts 
            if hasattr(stat_obj, 'consecutive_correct'):
                if correct:
                    stat_obj.consecutive_correct += 1
                    stat_obj.consecutive_incorrect = 0
                else: 
                    stat_obj.consecutive_incorrect += 1
                    stat_obj.consecutive_correct = 0
            
            # Update mastery level (based on accuracy with recency bias)
            if hasattr(stat_obj, 'mastery_level'):
                recent_weight = 0.7
                stat_obj.mastery_level = (recent_weight * int(correct) + (1 - recent_weight) * stat_obj.accuracy_rate)
            
            # Update streaks for subject stats 
            if hasattr(stat_obj, 'current_streak') and hasattr(stat_obj, 'best_streak'):
                if correct:
                    stat_obj.current_streak += 1
                    stat_obj.best_streak = max(stat_obj.best_streak, stat_obj.current_streak)
                else: 
                    stat_obj.current_streak = 0
            
            stat_obj.last_updated = datetime.now(timezone.utc)
            return stat_obj
            
        except Exception as e:
            print(f"Warning: Error updating stat object: {e}")
            return stat_obj
    
    def get_subject_performance_summary(self, student_id: str, subject: str) -> Dict:
        """Get comprehensive performance summary for a specific subject"""
        try:
            if not self.ensure_student_exists(student_id):
                return {}
            
            student = self.db.get_student(student_id)
            if not student:
                return {}

            # Subject-level stats 
            subject_attempts = [r for r in student.performance_history if r.subject == subject]
            subject_stat = student.subject_stats.get(subject)

            # Topic-level breakdown 
            topic_performance = {}
            for (subj, topic), stats in student.topic_stats.items():
                if subj == subject:
                    topic_performance[topic] = {
                        "attempts": stats.total_attempts,
                        "mastery_level": stats.mastery_level,
                        "accuracy": stats.accuracy_rate,
                        "avg_time": getattr(stats, 'average_time', 0),
                    }
            
            # Room activity 
            subject_rooms = []
            for room_id in student.active_rooms:
                if self.db.room_exists(room_id):
                    room = self.db.get_room(room_id)
                    if room and room.subject == subject:
                        subject_rooms.append(room)
           
            return {
                'subject': subject,
                'total_attempts': len(subject_attempts),
                'overall_accuracy': sum(1 for r in subject_attempts if r.correct) / len(subject_attempts) if subject_attempts else 0,
                'current_ability': student.subject_abilities.get(subject, 0.5),
                'mastery_level': subject_stat.mastery_level if subject_stat else 0.0,
                'current_streak': subject_stat.current_streak if subject_stat else 0,
                'best_streak': subject_stat.best_streak if subject_stat else 0,
                'topic_breakdown': topic_performance,
                'active_rooms': len([r for r in subject_rooms if r.active]),
                'total_time': sum(r.time_taken for r in subject_attempts),
                'avg_time_per_question': np.mean([r.time_taken for r in subject_attempts]) if subject_attempts else 0
            }
            
        except Exception as e:
            print(f"Error getting performance summary: {e}")
            return {}

    def get_learning_recommendations(self, student_id: str, subject: str) -> List[str]:
        """Get personalized learning recommendations for a subject"""
        try:
            summary = self.get_subject_performance_summary(student_id, subject)
            recommendations = []

            if not summary or summary['total_attempts'] == 0:
                recommendations.append(f"🎯 Start exploring {subject} - try basic questions first!")
                return recommendations
            
            accuracy = summary['overall_accuracy']
            ability = summary['current_ability']
            mastery = summary['mastery_level']
            
            # General performance recommendations 
            if accuracy < 0.5:
                recommendations.append(f"📚 Focus on fundamentals in {subject} - accuracy is below 50%")
                recommendations.append(f"💡 Try easier questions to build confidence")
            elif accuracy > 0.8:
                recommendations.append(f"🚀 Great progress in {subject}! Try more challenging questions")

            # Topic-specific recommendations 
            topic_breakdown = summary.get('topic_breakdown', {})
            if topic_breakdown:
                weak_topics = [topic for topic, stats in topic_breakdown.items() 
                              if stats['accuracy'] < 0.6 and stats['attempts'] >= 3]
                strong_topics = [topic for topic, stats in topic_breakdown.items() 
                               if stats['accuracy'] > 0.8 and stats['attempts'] >= 3]
                
                if weak_topics:
                    recommendations.append(f"🎯 Focus on: {', '.join(weak_topics[:3])}")
                
                if strong_topics and len(weak_topics) < 2:
                    unexplored_topics = set(self.subject_topics[subject]) - set(topic_breakdown.keys())
                    if unexplored_topics:
                        recommendations.append(f"🗺️ Explore new topics: {', '.join(list(unexplored_topics)[:2])}")
            
            # Room recommendations
            if summary['active_rooms'] == 0:
                recommendations.append(f"🏠 Create a focused learning room for {subject}")
            
            return recommendations[:5]  # Limit to top 5 recommendations
            
        except Exception as e:
            print(f"Error getting recommendations: {e}")
            return [f"Unable to generate recommendations for {subject} at this time."]


# ------------------------------------------------------------------------------
# Interactive Interface Functions (Enhanced with Error Handling)
# ------------------------------------------------------------------------------
def interactive_subject_selection(analyser: AdaptiveAIAnalyser) -> Optional[str]:
    """Interactive subject selection interface with error handling"""
    try:
        subjects = analyser.get_available_subjects()
        if not subjects:
            print("❌ No subjects available.")
            return None

        print("\nAvailable Subjects:")
        for i, subject in enumerate(subjects, 1):
            print(f"{i}. {subject}")
        
        while True:
            try:
                choice = input(f"\nSelect a subject (1-{len(subjects)}) or type subject name: ").strip()
                
                # Try numeric selection
                if choice.isdigit():
                    idx = int(choice) - 1
                    if 0 <= idx < len(subjects):
                        return subjects[idx]
                
                # Try name matching
                choice_lower = choice.lower()
                for subject in subjects:
                    if subject.lower() == choice_lower:
                        return subject
                
                print("❌ Invalid selection. Please try again.")
                
            except (ValueError, KeyboardInterrupt):
                print("❌ Invalid input. Please try again.")
    
    except Exception as e:
        print(f"Error in subject selection: {e}")
        return None
            

def interactive_room_creation(analyser: AdaptiveAIAnalyser, student_id: str, subject: str) -> Optional[str]:
    """Interactive room creation interface with error handling"""
    try:
        print(f"\n🏠 Create a Learning Room for {subject.title()}")
        print("Choose your focus level:")
        print("   1. Subject-level (all topics)")
        print("   2. Topic-level (specific topic)")
        print("   3. Subtopic-level (specific subtopic)")
        
        while True:
            choice = input("Select focus level (1-3): ").strip()

            if choice == "1":
                room_name = input("Enter room name (or press Enter for default): ").strip()
                return analyser.create_room(student_id, subject, room_name=room_name or None)
            
            elif choice == "2":
                topics = analyser.get_subject_topics(subject)
                if not topics:
                    print(f"❌ No topics available for {subject}")
                    return None
                    
                print(f"\nAvailable topics in {subject}:")
                for i, topic in enumerate(topics, 1):
                    print(f"   {i}. {topic}")

                while True:
                    try:
                        topic_idx = int(input(f"Select topic (1-{len(topics)}): ")) - 1
                        if 0 <= topic_idx < len(topics):
                            topic = topics[topic_idx]
                            room_name = input("Enter room name (or press Enter for default): ").strip()
                            return analyser.create_room(student_id, subject, topic=topic, room_name=room_name or None)
                        else:
                            print("❌ Invalid topic selection.")
                    except ValueError:
                        print("❌ Invalid input. Please try again.")
            
            elif choice == "3":
                topics = analyser.get_subject_topics(subject)
                if not topics:
                    print(f"❌ No topics available for {subject}")
                    return None
                    
                print(f"\nFirst, select a topic:")
                for i, topic in enumerate(topics, 1):
                    print(f"   {i}. {topic}")
                
                while True:
                    try:
                        topic_idx = int(input(f"Select topic (1-{len(topics)}): ")) - 1
                        if 0 <= topic_idx < len(topics):
                            topic = topics[topic_idx]
                            subtopics = analyser.get_topic_subtopics(subject, topic)
                            if not subtopics:
                                print(f"❌ No subtopics available for {topic}")
                                break
                                
                            print(f"\nAvailable subtopics in {topic}:")
                            for i, subtopic in enumerate(subtopics, 1):
                                print(f"   {i}. {subtopic}")
                            
                            subtopic_idx = int(input(f"Select subtopic (1-{len(subtopics)}): ")) - 1
                            if 0 <= subtopic_idx < len(subtopics):
                                subtopic = subtopics[subtopic_idx]
                                room_name = input("Enter room name (or press Enter for default): ").strip()
                                return analyser.create_room(student_id, subject, topic=topic, subtopic=subtopic, room_name=room_name or None)
                            else:
                                print("❌ Invalid subtopic selection.")
                        else:
                            print("❌ Invalid topic selection.")
                    except ValueError:
                        print("❌ Invalid input. Please try again.")
            
            else:
                print("❌ Invalid choice. Please select 1, 2, or 3.")
    
    except Exception as e:
        print(f"Error creating room: {e}")
        return None

def interactive_learning_session(analyser: AdaptiveAIAnalyser, student_id: str, subject: str, room_id: str = None, batch_size: int = 10):
    """Interactive learning session interface with robust error handling"""
    try:
        print(f"\n🎯 Start Learning in {subject.title()} Room")
        print(f"Current room: {room_id or 'None'}")
        print(f"Batch size: {batch_size}")
        
        while True:
            # Select questions 
            questions = analyser.select_batch_by_subject(student_id, subject, batch_size, room_id)
            if not questions:
                print("❌ No more questions available.")
                break
            
            print(f"\n📝 New batch of {len(questions)} questions:")
            
            for i, q in enumerate(questions, 1):
                try:
                    print(f"\n{'-'*40}")
                    print(f"Question {i}/{len(questions)}:")
                    print(f"Topic: {q.topic}")
                    print(f"Difficulty: {q.difficulty:.2f}")
                    print(f"\n{q.question}")
                    
                    if q.options:
                        print("\nOptions:")
                        for opt_key, opt_val in q.options.items():
                            print(f"  {opt_key}: {opt_val}")

                        # Get answer 
                        while True:
                            answer = input(f"\nYour answer ({'/'.join(q.options.keys())}): ").strip().upper()
                            if answer in q.options:
                                break
                            print("❌ Invalid option. Please try again.")
                    else:
                        answer = input("\nYour answer: ").strip()
                    
                    # Get confidence 
                    while True:
                        try:
                            confidence = int(input("Confidence (1-5): "))
                            if 1 <= confidence <= 5:
                                break
                            print("❌ Please enter a number between 1 and 5.")
                        except ValueError:
                            print("❌ Invalid input. Please enter a number.")
                    
                    # Record attempt 
                    correct = (answer == q.correct)
                    time_taken = random.randint(30, 180)  # Simulated time for now
                    
                    success = analyser.record_attempt(student_id, q.question_id, correct, time_taken, confidence, room_id)
                    if not success:
                        print("⚠️ Warning: Could not record this attempt properly.")

                    # Show immediate feedback 
                    print("\n" + ("✅ Correct!" if correct else "❌ Incorrect."))
                    print(f"Correct answer: {q.correct}")
                    
                except KeyboardInterrupt:
                    print("\n⚠️ Session interrupted by user.")
                    return
                except Exception as e:
                    print(f"⚠️ Error processing question {i}: {e}")
                    continue
            
            # Show batch summary 
            try:
                summary = analyser.get_subject_performance_summary(student_id, subject)
                if summary:
                    print(f"\n📊 Session Progress:")
                    print(f"   Accuracy: {summary['overall_accuracy']:.1%}")
                    print(f"   Current Ability: {summary['current_ability']:.2f}")
                else:
                    print("\n📊 Unable to retrieve session progress.")
            except Exception as e:
                print(f"⚠️ Error showing progress: {e}")

            # Ask to continue 
            try:
                if input("\nContinue with next batch? (y/n): ").lower() != 'y':
                    break
            except KeyboardInterrupt:
                print("\n👋 Session ended.")
                break
    
    except Exception as e:
        print(f"Error in learning session: {e}")


def load_questions(n_questions: int = 100) -> List[QuestionData]:
    """Load questions from JSON file with fallback to demo generation"""
    try:
        file_path = os.path.join("datasets", "math.json")
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as fp:
                raw_data = json.load(fp)
            questions = [QuestionData.from_json(item) for item in raw_data[:n_questions]]
            print(f"✅ Loaded {len(questions)} questions from {file_path}")
            return questions
        else:
            print(f"⚠️ File not found: {file_path}")
            return []
    except Exception as e:
        print(f"⚠️ Error loading questions: {e}")
        return []


# Recommendation visuals 
def print_recommendations(recommendations: List[str], subject: str):
    """Print formatted learning recommendations for a subject"""
    try:
        print(f"\n🎯 Learning Recommendations for {subject.title()}")
        print("=" * 50)
        
        if not recommendations:
            print("📝 No specific recommendations available yet.")
            print("   Complete more questions to get personalized suggestions!")
            return
        
        print(f"📊 Based on your performance in {subject}, here are your personalized recommendations:\n")
        
        for i, recommendation in enumerate(recommendations, 1):
            print(f"   {i}. {recommendation}")
        
        print(f"\n💡 Tip: Focus on one recommendation at a time for best results!")
        print(f"🔄 Recommendations update as you practice more questions.")
        
        # Wait for user to read
        input("\nPress Enter to continue...")
    
    except Exception as e:
        print(f"Error displaying recommendations: {e}")


def safe_get_student_for_visualization(analyser: AdaptiveAIAnalyser, student_id: str) -> Optional[Student]:
    """Safely get student for visualization functions"""
    try:
        if not analyser.ensure_student_exists(student_id):
            print(f"❌ Could not access student data for {student_id}")
            return None
        return analyser.db.get_student(student_id)
    except Exception as e:
        print(f"Error accessing student data: {e}")
        return None


def main():
    """Main execution flow with comprehensive error handling"""
    print("🎓 Enhanced SAT Math Tutor with Subject Focus")
    print("=" * 50)

    try:
        # Initialize with proper question loading 
        questions = load_questions(900)
        if not questions:
            print("❌ Failed to load questions. Exiting.")
            return 
        
        analyser = AdaptiveAIAnalyser(questions)

        # Get or create student ID 
        student_id = input("\n👤 Enter your student ID: ").strip()
        if not student_id:
            print("❌ Student ID cannot be empty.")
            return

        # Ensure student is registered
        if not analyser.ensure_student_exists(student_id):
            print("❌ Failed to register student.")
            return

        while True:
            try:
                print("\n📚 Main Menu:")
                print("1. Start new learning session")
                print("2. Create learning room")
                print("3. View performance summary")
                print("4. Get learning recommendations")
                print("5. Visualize subject performance")
                print("6. Exit")

                choice = input("\nEnter your choice (1-6): ").strip()

                if choice == "1":
                    subject = interactive_subject_selection(analyser)
                    if not subject:
                        continue
                    
                    room_id = None
                    student = analyser.db.get_student(student_id)
                    
                    if student and input("Use a learning room? (y/n): ").lower() == 'y':
                        if student.active_rooms:
                            print("\nActive rooms:")
                            valid_rooms = []
                            for i, rid in enumerate(student.active_rooms):
                                if analyser.db.room_exists(rid):
                                    room = analyser.db.get_room(rid)
                                    if room:
                                        print(f"{i+1}. {room.name}")
                                        valid_rooms.append(rid)
                            
                            if valid_rooms:
                                try:
                                    room_idx = int(input("Select room number (or 0 for new): ")) - 1
                                    if 0 <= room_idx < len(valid_rooms):
                                        room_id = valid_rooms[room_idx]
                                except (ValueError, IndexError):
                                    pass
                        
                        if not room_id:
                            room_id = interactive_room_creation(analyser, student_id, subject)
                    
                    interactive_learning_session(analyser, student_id, subject, room_id)
                
                elif choice == "2":
                    subject = interactive_subject_selection(analyser)
                    if subject:
                        interactive_room_creation(analyser, student_id, subject)
                
                elif choice == "3":
                    subject = interactive_subject_selection(analyser)
                    if subject:
                        summary = analyser.get_subject_performance_summary(student_id, subject)
                        if summary:
                            print_performance_summary(summary, subject)
                        else:
                            print("❌ No performance data available.")
                
                elif choice == "4":
                    subject = interactive_subject_selection(analyser)
                    if subject:
                        recommendations = analyser.get_learning_recommendations(student_id, subject)
                        print_recommendations(recommendations, subject)
                
                elif choice == "5":
                    subject = interactive_subject_selection(analyser)
                    if subject:
                        student = safe_get_student_for_visualization(analyser, student_id)
                        if student:
                            try:
                                plot_subject_bandit_posteriors(analyser, student, subject)
                                plot_subject_learning_performance(analyser, student, subject)
                                plot_subject_topic_breakdown(analyser, student, subject)
                                plot_subject_learning_rooms(analyser, student, learning_rooms, subject)
                                plot_subject_progress_dashboard(analyser, student, subject)
                            except Exception as e:
                                print(f"⚠️ Error generating visualizations: {e}")
                        else:
                            print("❌ Could not access student data for visualization.")
                
                elif choice == "6":
                    print("\n👋 Thank you for learning with us!")
                    break
                
                else:
                    print("❌ Invalid choice. Please try again.")
        
            except KeyboardInterrupt:
                print("\n\n👋 Session interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")
                print("Please try again.")
    
    except Exception as e:
        print(f"❌ Critical error in main execution: {e}")
        print("Application will exit.")

if __name__ == "__main__":
    main()