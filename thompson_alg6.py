"""
thompson_alg6.py - Enhanced Thompson Sampling SAT-Math Tutor with Subject Focus and Room-based Learning
"""

# Enhanced Thompson Sampling SAT-Math Tutor with Subject Focus
# Interactive Subject Selection and Room-based Learning

import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta as beta_dist
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Union, Tuple
import pandas as pd
from collections import defaultdict
import warnings

from visual import plot_subject_bandit_posteriors, plot_subject_learning_performance, plot_subject_learning_rooms, plot_subject_progress_dashboard, plot_subject_topic_breakdown, print_performance_summary
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# ------------------------------------------------------------------------------
# Core Classes (Enhanced with Subject Focus)
# ------------------------------------------------------------------------------

@dataclass
class QuestionData:
    question_id: str
    question: str
    question_type: str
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
    created_at: datetime = field(default_factory=datetime.utcnow)

@dataclass
class SubjectStats:
    id: str
    student_id: str
    subject: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    average_time: float = 0.0
    mastery_level: float = 0.0
    current_streak: int = 0
    best_streak: int = 0
    trend: str = "stable"
    last_updated: datetime = field(default_factory=datetime.utcnow)

@dataclass
class TopicStats:
    id: str
    student_id: str
    subject: str
    topic: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    average_time: float = 0.0
    consecutive_correct: int = 0
    consecutive_incorrect: int = 0
    mastery_level: float = 0.0
    priority_score: float = 0.0
    trend: str = "stable"
    last_updated: datetime = field(default_factory=datetime.utcnow)

@dataclass
class SubtopicStats:
    id: str
    student_id: str
    subject: str
    topic: str
    subtopic: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    consecutive_correct: int = 0
    consecutive_incorrect: int = 0
    mastery_level: float = 0.0
    priority_score: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)

@dataclass
class LearningRoom:
    id: str
    name: str
    subject: str
    topic: Optional[str] = None
    subtopic: Optional[str] = None
    focus_mode: str = "subject"  # "subject", "topic", "subtopic"
    student_id: str = ""
    questions_attempted: int = 0
    accuracy_rate: float = 0.0
    session_start: datetime = field(default_factory=datetime.utcnow)
    last_activity: datetime = field(default_factory=datetime.utcnow)
    active: bool = True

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
    created_at: datetime = field(default_factory=datetime.utcnow)

class SubjectThompsonSampling:
    """Thompson Sampling tailored for specific subjects"""
    def __init__(self, subject: str, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        self.subject = subject
        self.alpha = float(alpha_prior)
        self.beta = float(beta_prior)
        self.history = [(self.alpha, self.beta)]

    def sample(self) -> float:
        return float(np.random.beta(self.alpha, self.beta))

    def update(self, reward: float):
        self.alpha += reward
        self.beta += (1.0 - reward)
        self.history.append((self.alpha, self.beta))

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)
    
    @property 
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    @property
    def confidence(self) -> float:
        """Confidence based on number of updates"""
        return min(1.0, (self.alpha + self.beta - 2) / 20.0)

class AdaptiveAIAnalyser:
    def __init__(self, questions: List[QuestionData]):
        # Initialize core data structures
        self.questions = {q.question_id: q for q in questions}
        self.students: Dict[str, Student] = {}
        self.learning_rooms: Dict[str, LearningRoom] = {}
        
        # Initialize subject-specific data structures
        self.available_subjects = set()
        self.subject_topics = defaultdict(set)
        self.topic_subtopics = defaultdict(set)
        
        # Initialize bandits
        self.subject_bandits = {}
        self.topic_bandits = {}
        self.subtopic_bandits = {}
        
        # Question similarity matrix
        self.question_vectors = self._compute_question_vectors(questions)
        self.similarity_matrix = cosine_similarity(self.question_vectors)
        
        # Process questions
        for q in questions:
            self.available_subjects.add(q.subject)
            self.subject_topics[q.subject].add(q.topic)
            self.topic_subtopics[(q.subject, q.topic)].add(q.subtopic)
            
            # Initialize bandits
            if q.subject not in self.subject_bandits:
                self.subject_bandits[q.subject] = SubjectThompsonSampling(q.subject)
            
            topic_key = (q.subject, q.topic)
            if topic_key not in self.topic_bandits:
                self.topic_bandits[topic_key] = SubjectThompsonSampling(q.subject)
            
            subtopic_key = (q.subject, q.topic, q.subtopic)
            if subtopic_key not in self.subtopic_bandits:
                self.subtopic_bandits[subtopic_key] = SubjectThompsonSampling(q.subject)

    def _compute_question_vectors(self, questions: List[QuestionData]) -> np.ndarray:
        """Compute feature vectors for questions"""
        n_questions = len(questions)
        vectors = np.zeros((n_questions, 4))  # [difficulty, subject_id, topic_id, subtopic_id]
        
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

    def register_student(self, student_id: str, preferred_subjects: List[str] = None):
        """Register a new student with optional preferred subjects"""
        if student_id not in self.students:
            student = Student(id=student_id)
            if preferred_subjects:
                student.preferred_subjects = preferred_subjects
                # Initialize subject abilities
                for subject in preferred_subjects:
                    student.subject_abilities[subject] = 0.5
                    student.ability_history[subject] = [0.5]
            else:
                # Initialize all subjects with default ability
                for subject in self.available_subjects:
                    student.subject_abilities[subject] = 0.5
                    student.ability_history[subject] = [0.5]
            
            self.students[student_id] = student

    def create_room(self, student_id: str, subject: str, topic: str = None, 
                   subtopic: str = None, room_name: str = None) -> str:
        """Create a learning room focused on specific subject/topic/subtopic"""
        self.register_student(student_id)
        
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
        room_id = f"room_{len(self.learning_rooms) + 1}_{student_id}_{subject}"
        
        room = LearningRoom(
            id=room_id,
            name=room_name,
            subject=subject,
            topic=topic,
            subtopic=subtopic,
            focus_mode=focus_mode,
            student_id=student_id
        )
        
        self.learning_rooms[room_id] = room
        self.students[student_id].active_rooms.append(room_id)
        
        print(f"🏠 Created learning room: '{room_name}' (ID: {room_id})")
        print(f"   Focus: {focus_mode.title()}-level learning")
        print(f"   Subject: {subject}" + (f", Topic: {topic}" if topic else "") + 
              (f", Subtopic: {subtopic}" if subtopic else ""))
        
        return room_id

    def get_available_subjects(self) -> List[str]:
        """Get list of available subjects"""
        return sorted(list(self.available_subjects))

    def get_subject_topics(self, subject: str) -> List[str]:
        """Get available topics for a subject"""
        return sorted(list(self.subject_topics.get(subject, set())))

    def get_topic_subtopics(self, subject: str, topic: str) -> List[str]:
        """Get available subtopics for a subject-topic combination"""
        return sorted(list(self.topic_subtopics.get((subject, topic), set())))

    def select_batch_by_subject(self, student_id: str, subject: str, 
                              batch_size: int = 10, room_id: str = None) -> List[QuestionData]:
        """Select questions using Thompson Sampling and similarity"""
        student = self.students.get(student_id)
        if not student:
            return []

        # Get available questions for subject/room
        available_questions = [q for q in self.questions.values() if q.subject == subject]
        if room_id and room_id in self.learning_rooms:
            room = self.learning_rooms[room_id]
            if room.topic:
                available_questions = [q for q in available_questions if q.topic == room.topic]
            if room.subtopic:
                available_questions = [q for q in available_questions if q.subtopic == room.subtopic]

        if not available_questions:
            return []

        # Score questions
        scored_questions = []
        recent_questions = []
        if student.performance_history:
            recent_questions = [
                self.questions[r.question_id] for r in student.performance_history[-5:]
            ]

        for q in available_questions:
            # Base score from Thompson Sampling
            base_score = self._compute_question_score(student, q)
            
            # Similarity adjustment
            similarity_score = 0
            if recent_questions:
                # Find question indices
                q_idx = list(self.questions.keys()).index(q.question_id)
                recent_indices = [
                    list(self.questions.keys()).index(rq.question_id) 
                    for rq in recent_questions
                ]
                
                # Average similarity to recent questions
                similarities = self.similarity_matrix[q_idx, recent_indices]
                similarity_score = np.mean(similarities)
            
            # Combine scores
            final_score = 0.7 * base_score + 0.3 * (1 - similarity_score)  # Prefer less similar questions
            scored_questions.append((q, final_score))

        # Select questions
        scored_questions.sort(key=lambda x: x[1], reverse=True)
        top_candidates = scored_questions[:min(len(scored_questions), batch_size * 3)]
        
        selected = []
        used_ids = set()
        
        while len(selected) < batch_size and top_candidates:
            # Add randomness to selection
            weights = np.array([score for _, score in top_candidates])
            weights = weights / weights.sum()
            idx = np.random.choice(len(top_candidates), p=weights)
            
            question = top_candidates[idx][0]
            if question.question_id not in used_ids:
                selected.append(question)
                used_ids.add(question.question_id)
            
            top_candidates.pop(idx)

        return selected

    def _compute_question_score(self, student: Student, question: QuestionData) -> float:
        """Compute selection score for a question considering multiple factors"""
        # Get relevant stats
        subject_stat = student.subject_stats.get(question.subject)
        topic_stat = student.topic_stats.get((question.subject, question.topic))
        subtopic_stat = student.subtopic_stats.get(
            (question.subject, question.topic, question.subtopic)
        )
        
        # Get bandit samples
        subject_sample = self.subject_bandits[question.subject].sample()
        topic_sample = self.topic_bandits[(question.subject, question.topic)].sample()
        subtopic_sample = self.subtopic_bandits[
            (question.subject, question.topic, question.subtopic)
        ].sample()
        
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
        
        return float(score)

    def record_attempt(self, student_id: str, question_id: str, correct: bool, 
                      time_taken: int, confidence_level: int, room_id: str = None):
        """Record an attempt and update all relevant statistics"""
        student = self.students[student_id]
        question = self.questions[question_id]
        
        # Calculate reward
        speed_factor = min(1.0, 60.0 / max(time_taken, 30))  # Normalize time taken
        confidence_factor = confidence_level / 5.0
        reward = 0.7 * float(correct) + 0.15 * speed_factor + 0.15 * confidence_factor
        
        # Update bandits
        self.subject_bandits[question.subject].update(reward)
        self.topic_bandits[(question.subject, question.topic)].update(reward)
        self.subtopic_bandits[(question.subject, question.topic, question.subtopic)].update(reward)
        
        # Create attempt record
        attempt = AttemptRecord(
            id=f"att_{len(student.performance_history)+1}",
            student_id=student_id,
            question_id=question_id,
            timestamp=datetime.utcnow(),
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
        
        # Update subject ability
        current_ability = student.subject_abilities.get(question.subject, 0.5)
        lr = 0.1 / (1 + len([a for a in student.performance_history 
                            if a.subject == question.subject]) * 0.1)
        if correct:
            new_ability = current_ability + lr * (question.difficulty - current_ability)
        else:
            new_ability = current_ability - lr * (question.difficulty - current_ability)
        student.subject_abilities[question.subject] = float(np.clip(new_ability, 0.0, 1.0))
        
        # Update stats
        self._update_stats(student, question, correct, time_taken)
        
        # Update room stats if applicable
        if room_id and room_id in self.learning_rooms:
            room = self.learning_rooms[room_id]
            room.questions_attempted += 1
            room.accuracy_rate = (room.accuracy_rate * (room.questions_attempted - 1) + 
                                float(correct)) / room.questions_attempted
            room.last_activity = datetime.utcnow()

    def _update_stats(self, student: Student, question: QuestionData, 
                     correct: bool, time_taken: int):
        """Update all hierarchical statistics"""
        # Update subject stats
        subject_stat = student.subject_stats.setdefault(
            question.subject,
            SubjectStats(
                id=f"{student.id}_subj_{question.subject}",
                student_id=student.id,
                subject=question.subject
            )
        )
        self._update_stat_object(subject_stat, correct, time_taken)
        
        # Update topic stats
        topic_key = (question.subject, question.topic)
        topic_stat = student.topic_stats.setdefault(
            topic_key,
            TopicStats(
                id=f"{student.id}_top_{topic_key}",
                student_id=student.id,
                subject=question.subject,
                topic=question.topic
            )
        )
        self._update_stat_object(topic_stat, correct, time_taken)
        
        # Update subtopic stats
        subtopic_key = (question.subject, question.topic, question.subtopic)
        subtopic_stat = student.subtopic_stats.setdefault(
            subtopic_key,
            SubtopicStats(
                id=f"{student.id}_sub_{subtopic_key}",
                student_id=student.id,
                subject=question.subject,
                topic=question.topic,
                subtopic=question.subtopic
            )
        )
        self._update_stat_object(subtopic_stat, correct, time_taken)

    def _update_stat_object(self, stat_obj, correct: bool, time_taken: int):
        """Generic method to update any stat object"""
        stat_obj.total_attempts += 1
        stat_obj.correct_answers += int(correct)
        stat_obj.accuracy_rate = stat_obj.correct_answers / stat_obj.total_attempts
        
        # Update average time
        if hasattr(stat_obj, 'average_time'):
            stat_obj.average_time = ((stat_obj.average_time * (stat_obj.total_attempts - 1) 
                                    + time_taken) / stat_obj.total_attempts)
        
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
            stat_obj.mastery_level = (recent_weight * int(correct) + 
                                    (1 - recent_weight) * stat_obj.accuracy_rate)
        
        # Update streaks for subject stats
        if hasattr(stat_obj, 'current_streak') and hasattr(stat_obj, 'best_streak'):
            if correct:
                stat_obj.current_streak += 1
                stat_obj.best_streak = max(stat_obj.best_streak, stat_obj.current_streak)
            else:
                stat_obj.current_streak = 0
        
        stat_obj.last_updated = datetime.utcnow()

    def get_subject_performance_summary(self, student_id: str, subject: str) -> Dict:
        """Get comprehensive performance summary for a specific subject"""
        if student_id not in self.students:
            return {}
        
        student = self.students[student_id]
        
        # Subject-level stats
        subject_attempts = [r for r in student.performance_history if r.subject == subject]
        subject_stat = student.subject_stats.get(subject)
        
        # Topic-level breakdown
        topic_performance = {}
        for (subj, topic), stats in student.topic_stats.items():
            if subj == subject:
                topic_performance[topic] = {
                    'accuracy': stats.accuracy_rate,
                    'attempts': stats.total_attempts,
                    'mastery_level': stats.mastery_level,
                    'avg_time': stats.average_time
                }
        
        # Room activity
        subject_rooms = [room for room in self.learning_rooms.values() 
                        if room.subject == subject and room.student_id == student_id]
        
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

    def get_learning_recommendations(self, student_id: str, subject: str) -> List[str]:
        """Get personalized learning recommendations for a subject"""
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

# ------------------------------------------------------------------------------
# Interactive Interface Functions
# ------------------------------------------------------------------------------

def interactive_subject_selection(tutor: AdaptiveAIAnalyser) -> str:
    """Interactive subject selection interface"""
    subjects = tutor.get_available_subjects()
    
    print("\n📚 Available Subjects:")
    for i, subject in enumerate(subjects, 1):
        print(f"   {i}. {subject.title()}")
    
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

def interactive_room_creation(tutor: AdaptiveAIAnalyser, student_id: str, 
                            subject: str) -> str:
    """Interactive room creation interface"""
    
    print(f"\n🏠 Create a Learning Room for {subject.title()}")
    print("Choose your focus level:")
    print("   1. Subject-level (all topics)")
    print("   2. Topic-level (specific topic)")
    print("   3. Subtopic-level (specific subtopic)")
    
    while True:
        choice = input("Select focus level (1-3): ").strip()
        
        if choice == "1":
            room_name = input("Enter room name (or press Enter for default): ").strip()
            return tutor.create_room(student_id, subject, room_name=room_name or None)
        
        elif choice == "2":
            topics = tutor.get_subject_topics(subject)
            print(f"\nAvailable topics in {subject}:")
            for i, topic in enumerate(topics, 1):
                print(f"   {i}. {topic}")
            
            while True:
                try:
                    topic_idx = int(input(f"Select topic (1-{len(topics)}): ")) - 1
                    if 0 <= topic_idx < len(topics):
                        topic = topics[topic_idx]
                        room_name = input("Enter room name (or press Enter for default): ").strip()
                        return tutor.create_room(student_id, subject, topic=topic, room_name=room_name or None)
                except ValueError:
                    print("❌ Invalid input. Please enter a number.")
        
        elif choice == "3":
            topics = tutor.get_subject_topics(subject)
            print(f"\nFirst, select a topic:")
            for i, topic in enumerate(topics, 1):
                print(f"   {i}. {topic}")
            
            while True:
                try:
                    topic_idx = int(input(f"Select topic (1-{len(topics)}): ")) - 1
                    if 0 <= topic_idx < len(topics):
                        topic = topics[topic_idx]
                        subtopics = tutor.get_topic_subtopics(subject, topic)
                        print(f"\nAvailable subtopics in {topic}:")
                        for i, subtopic in enumerate(subtopics, 1):
                            print(f"   {i}. {subtopic}")
                        
                        subtopic_idx = int(input(f"Select subtopic (1-{len(subtopics)}): ")) - 1
                        if 0 <= subtopic_idx < len(subtopics):
                            subtopic = subtopics[subtopic_idx]
                            room_name = input("Enter room name (or press Enter for default): ").strip()
                            return tutor.create_room(student_id, subject, topic=topic, 
                                                   subtopic=subtopic, room_name=room_name or None)
                except ValueError:
                    print("❌ Invalid input. Please enter a number.")
        
        print("❌ Invalid choice. Please select 1, 2, or 3.")

def interactive_learning_session(tutor: AdaptiveAIAnalyser, student_id: str, 
                               subject: str, room_id: str = None, batch_size: int = 10):
    """Run an interactive learning session"""
    print(f"\n📚 Starting learning session for {subject.title()}")
    if room_id:
        room = tutor.learning_rooms[room_id]
        print(f"Room: {room.name}")
    
    while True:
        # Select questions
        questions = tutor.select_batch_by_subject(student_id, subject, batch_size, room_id)
        if not questions:
            print("❌ No more questions available.")
            break
        
        print(f"\n📝 New batch of {len(questions)} questions:")
        for i, q in enumerate(questions, 1):
            print(f"\n{'-'*40}")
            print(f"Question {i}/{len(questions)}:")
            print(f"Topic: {q.topic}")
            print(f"Difficulty: {q.difficulty:.2f}")
            print(f"\n{q.question}")
            
            print("\nOptions:")
            for opt_key, opt_val in q.options.items():
                print(f"  {opt_key}: {opt_val}")
            
            # Get answer
            while True:
                answer = input(f"\nYour answer ({'/'.join(q.options.keys())}): ").strip().upper()
                if answer in q.options:
                    break
                print("❌ Invalid option. Please try again.")
            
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
            tutor.record_attempt(student_id, q.question_id, correct, time_taken, 
                               confidence, room_id)
            
            # Show immediate feedback
            print("\n" + ("✅ Correct!" if correct else "❌ Incorrect."))
            print(f"Correct answer: {q.correct}")
        
        # Show batch summary
        summary = tutor.get_subject_performance_summary(student_id, subject)
        print(f"\n📊 Session Progress:")
        print(f"   Accuracy: {summary['overall_accuracy']:.1%}")
        print(f"   Current Ability: {summary['current_ability']:.2f}")
        
        # Ask to continue
        if input("\nContinue with next batch? (y/n): ").lower() != 'y':
            break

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
            return generate_demo_questions(n_questions)
    except Exception as e:
        print(f"⚠️ Error loading questions: {e}")
        return generate_demo_questions(n_questions)

# Recommendation visuals 
def print_recommendations(recommendations: List[str], subject: str):
    """Print formatted learning recommendations for a subject"""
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


def main():
    """Main execution flow"""
    print("🎓 Enhanced SAT Math Tutor with Subject Focus")
    print("=" * 50)
    
    # Initialize with proper question loading
    questions = load_questions(900)
    if not questions:
        print("❌ Failed to load questions. Exiting.")
        return
        
    tutor = AdaptiveAIAnalyser(questions)
    
    # Get or create student ID
    student_id = input("\n👤 Enter your student ID: ").strip()
    
    while True:
        print("\n📚 Main Menu:")
        print("1. Start new learning session")
        print("2. Create learning room")
        print("3. View performance summary")
        print("4. Get learning recommendations")
        print("5. Visualize subject performance")
        print("6. Exit")
        
        choice = input("\nSelect option (1-6): ").strip()
        
        try:
            if choice == "1":
                subject = interactive_subject_selection(tutor)
                if not subject:
                    print("❌ No subjects available.")
                    continue
                    
                room_id = None
                if input("Use a learning room? (y/n): ").lower() == 'y':
                    if tutor.students[student_id].active_rooms:
                        print("\nActive rooms:")
                        for i, rid in enumerate(tutor.students[student_id].active_rooms, 1):
                            room = tutor.learning_rooms[rid]
                            print(f"{i}. {room.name}")
                        try:
                            room_idx = int(input("Select room number (or 0 for new): ")) - 1
                            if room_idx >= 0:
                                room_id = tutor.students[student_id].active_rooms[room_idx]
                        except (ValueError, IndexError):
                            pass
                    
                    if not room_id:
                        room_id = interactive_room_creation(tutor, student_id, subject)
                
                interactive_learning_session(tutor, student_id, subject, room_id)
            
            elif choice == "2":
                subject = interactive_subject_selection(tutor)
                if subject:
                    interactive_room_creation(tutor, student_id, subject)
                else:
                    print("❌ No subjects available.")
            
            elif choice == "3":
                subject = interactive_subject_selection(tutor)
                if subject:
                    summary = tutor.get_subject_performance_summary(student_id, subject)
                    print_performance_summary(summary, subject)
                else:
                    print("❌ No subjects available.")
            
            elif choice == "4":
                subject = interactive_subject_selection(tutor)
                if subject:
                    recommendations = tutor.get_learning_recommendations(student_id, subject)
                    print_recommendations(recommendations, subject)
                else:
                    print("❌ No subjects available.")
            
            elif choice == "5": 
                plot_subject_bandit_posteriors(tutor, student_id, "Math")
                plot_subject_learning_performance(tutor, student_id, "Math")
                plot_subject_topic_breakdown(tutor, student_id, "Math")
                plot_subject_learning_rooms(tutor, student_id, "Math")
                plot_subject_progress_dashboard(tutor, student_id, "Math")

            elif choice == "6":
                print("\n👋 Thank you for learning with us!")
                break
            
            else:
                print("❌ Invalid choice. Please try again.")
                
        except Exception as e:
            print(f"❌ An error occurred: {e}")
            print("Please try again.")

if __name__ == "__main__":
    main() 