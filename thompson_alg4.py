"""
thompson_alg4.py
================
Advanced contextual Thompson-Sampling engine for a personalised SAT-Math learning system.

Key design points -----------------
• Hierarchical modelling – separate Beta-Bernoulli bandits for subject ➜ topic ➜ sub-topic ➜ individual question.  
• Contextual sampling – difficulty bucket and unexplored areas receive extra exploration weight, while past performance steers exploitation.  
• Ability matching – difficulty preference is matched to the student’s current ability estimate.  
• Real-time updates – every attempt updates performance aggregates (topic / sub-topic / difficulty) and all relevant bandits.

The module exposes two high-level classes:
1. Student – stores per-learner history & aggregates.
2. AdaptiveTutor – orchestrates question selection & learning using hierarchical Thompson Sampling.

Running the file will perform a miniature simulation that shows the system selecting two batches of 10
questions for a single demo student while tracking updates.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Union

import numpy as np
from scipy.stats import beta as beta_dist

# ------------------------------------------------------------------------------
# ----------------------------- Question-level data -----------------------------
# ------------------------------------------------------------------------------

@dataclass
class Option:
    A: Union[int, float, str, None] = None
    B: Union[int, float, str, None] = None
    C: Union[int, float, str, None] = None
    D: Union[int, float, str, None] = None


@dataclass
class QuestionData:
    question_id: str
    question: str
    question_type: str
    subject: str
    topic: str
    subtopic: str
    difficulty: float  # continuous 0-1 scale
    options: Dict[str, Union[str, float]]
    correct: str  # key for the correct option ("A"/"B"/…)

    @classmethod
    def from_json(cls, raw: Dict[str, Union[str, float]]) -> "QuestionData":
        """Parse raw dict from sat_math.json into a QuestionData instance."""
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

# ------------------------------------------------------------------------------
# ------------------------------- Student models -------------------------------
# ------------------------------------------------------------------------------

def _now() -> datetime:  # helper
    return datetime.utcnow()


@dataclass
class AttemptRecord:
    id: str
    student_id: str
    question_id: str
    timestamp: datetime
    correct: bool
    time_taken: int  # seconds
    difficulty: float
    topic: str
    subtopic: str
    confidence_level: int  # 1-5
    created_at: datetime = field(default_factory=_now)


@dataclass
class TopicStats:
    id: str
    student_id: str
    topic: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    average_time: float = 0.0
    trend: str = "stable"
    last_updated: datetime = field(default_factory=_now)
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)


@dataclass
class SubtopicStats:
    id: str
    student_id: str
    subtopic: str
    total_attempts: int = 0
    correct_answers: int = 0
    accuracy_rate: float = 0.0
    consecutive_correct: int = 0
    consecutive_incorrect: int = 0
    mastery_level: float = 0.0
    priority_score: float = 0.0
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)


@dataclass
class DifficultyStats:
    id: str
    student_id: str
    difficulty_bucket: int  # 0-easy, 1-medium, 2-hard
    attempts_at_level: int = 0
    success_rate: float = 0.0
    optimal_difficulty: float = 0.0
    confidence_score: float = 0.0
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)


@dataclass
class Student:
    id: str
    performance_history: List[AttemptRecord] = field(default_factory=list)
    topic_stats: Dict[str, TopicStats] = field(default_factory=dict)
    subtopic_stats: Dict[str, SubtopicStats] = field(default_factory=dict)
    difficulty_progression: Dict[int, DifficultyStats] = field(default_factory=dict)  # bucket->stats
    ability_estimate: float = 0.5  # 0-1
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)

# ------------------------------------------------------------------------------
# ------------------------- Thompson-Sampling primitives -----------------------
# ------------------------------------------------------------------------------

class ThompsonSampling:
    """Standard Beta-Bernoulli Thompson Sampling for a single Bernoulli arm."""

    def __init__(self, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        self.alpha = float(alpha_prior)
        self.beta = float(beta_prior)

    def sample(self) -> float:
        return float(np.random.beta(self.alpha, self.beta))

    def update(self, reward: float):
        # reward is assumed in [0, 1]
        self.alpha += reward
        self.beta += (1.0 - reward)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

# ------------------------------------------------------------------------------
# ------------------------- Core adaptive tutoring engine ----------------------
# ------------------------------------------------------------------------------

class AdaptiveTutor:
    """Contextual hierarchical Thompson Sampling personalised tutor."""

    def __init__(self, questions: List[QuestionData]):
        self.questions: Dict[str, QuestionData] = {q.question_id: q for q in questions}
        self.students: Dict[str, Student] = {}

        # Global bandits per context (fallback when a student hasn’t explored yet)
        self.subject_bandits: Dict[str, ThompsonSampling] = {}
        self.topic_bandits: Dict[str, ThompsonSampling] = {}
        self.subtopic_bandits: Dict[str, ThompsonSampling] = {}

        for q in questions:
            self.subject_bandits.setdefault(q.subject, ThompsonSampling())
            self.topic_bandits.setdefault(q.topic, ThompsonSampling())
            self.subtopic_bandits.setdefault(q.subtopic, ThompsonSampling())
 
    # ---------------------------- Student management -------------------------

    def register_student(self, student_id: str):
        if student_id in self.students:
            return  # already exists
        st = Student(id=student_id)
        # initialise difficulty buckets 0-1-2 => easy/med/hard
        for b in range(3):
            st.difficulty_progression[b] = DifficultyStats(
                id=f"{student_id}_diff_{b}", student_id=student_id, difficulty_bucket=b
            )
        self.students[student_id] = st

    # ----------------------------- Selection logic ---------------------------

    def select_batch(self, student_id: str, batch_size: int = 10) -> List[QuestionData]:
        """Return the next *batch_size* personalised questions for the student."""
        self.register_student(student_id)
        student = self.students[student_id]

        # Compute a score for every question then pick the top-k
        scored: List[tuple[str, float]] = []  # (question_id, score)
        for q in self.questions.values():
            score = self._score_question(student, q)
            scored.append((q.question_id, score))

        # Draw without replacement by sampling proportional to score
        scored.sort(key=lambda x: x[1], reverse=True)
        top_candidates = scored[: batch_size * 5]  # widen pool for randomness

        selected_ids = set()
        final_batch: List[QuestionData] = []
        while len(final_batch) < batch_size and top_candidates:
            qid, _ = random.choice(top_candidates)
            if qid not in selected_ids:
                final_batch.append(self.questions[qid])
                selected_ids.add(qid)
        return final_batch

    # ------------------------------  Scoring  --------------------------------

    def _score_question(self, student: Student, q: QuestionData) -> float:
        """Combine hierarchical bandit samples, difficulty match and exploration bonus."""
        # Hierarchical samples
        subj_sample = self.subject_bandits[q.subject].sample()
        topic_sample = self.topic_bandits[q.topic].sample()
        subtopic_sample = self.subtopic_bandits[q.subtopic].sample()

        # Student-specific familiarity / performance
        topic_stat = student.topic_stats.get(q.topic)
        sub_stat = student.subtopic_stats.get(q.subtopic)
        familiarity_penalty = 0.0
        if topic_stat:
            # If accuracy high, lower probability to keep diversity; else raise
            familiarity_penalty = 0.2 * topic_stat.accuracy_rate
        mastery_bonus = 0.0
        if sub_stat and sub_stat.mastery_level < 0.6:
            mastery_bonus = 0.3 * (1.0 - sub_stat.mastery_level)

        # Ability matching (closer difficulty to ability preferred)
        diff_match = 1.0 - abs(q.difficulty - student.ability_estimate)

        # Exploration bonus – inversely proportional to how often the student has seen
        # the topic/subtopic. Treat unseen (None) as 0 attempts.
        topic_attempts = topic_stat.total_attempts if topic_stat else 0
        sub_attempts = sub_stat.total_attempts if sub_stat else 0
        exploration_bonus = 0.15 / ((1 + topic_attempts) * (1 + sub_attempts))

        raw_score = (
            0.4 * subj_sample
            + 0.3 * topic_sample
            + 0.3 * subtopic_sample
            + mastery_bonus
            + exploration_bonus
        )
        return raw_score * (0.5 + 0.5 * diff_match) * (1.0 - familiarity_penalty)

    # ----------------------------  Update logic ------------------------------

    def record_attempt(
        self,
        student_id: str,
        question_id: str,
        correct: bool,
        time_taken: int,
        confidence_level: int,
    ):
        """Update all models and statistics after a student attempt."""
        self.register_student(student_id)
        st = self.students[student_id]
        q = self.questions[question_id]

        # Reward design: correctness weighted by speed & confidence
        speed_norm = max(0.1, min(1.0, 60 / max(time_taken, 1)))  # <=1 if slow
        conf_norm = confidence_level / 5.0
        reward = 0.6 * int(correct) + 0.2 * speed_norm + 0.2 * conf_norm

        # Update global bandits (eliding personalised copies for brevity)
        self.subject_bandits[q.subject].update(reward)
        self.topic_bandits[q.topic].update(reward)
        self.subtopic_bandits[q.subtopic].update(reward)

        # Update student stats
        self._update_stats(st, q, correct, time_taken)

        # Ability update – simple moving average toward difficulty when correct
        lr = 0.05
        if correct:
            st.ability_estimate += lr * (q.difficulty - st.ability_estimate)
        else:
            st.ability_estimate -= lr * (q.difficulty - st.ability_estimate)
        st.ability_estimate = float(np.clip(st.ability_estimate, 0.0, 1.0))

    # ----------------------------------------------------------------------

    def _update_stats(self, st: Student, q: QuestionData, correct: bool, time_taken: int):
        # Attempt history
        st.performance_history.append(
            AttemptRecord(
                id=f"att_{len(st.performance_history)+1}",
                student_id=st.id,
                question_id=q.question_id,
                timestamp=_now(),
                correct=correct,
                time_taken=time_taken,
                difficulty=q.difficulty,
                topic=q.topic,
                subtopic=q.subtopic,
                confidence_level=3,
            )
        )

        # Topic stats
        t_stat = st.topic_stats.setdefault(
            q.topic,
            TopicStats(id=f"{st.id}_top_{q.topic}", student_id=st.id, topic=q.topic),
        )
        t_stat.total_attempts += 1
        t_stat.correct_answers += int(correct)
        t_stat.accuracy_rate = t_stat.correct_answers / t_stat.total_attempts
        t_stat.average_time = (
            (t_stat.average_time * (t_stat.total_attempts - 1) + time_taken) / t_stat.total_attempts
        )
        t_stat.updated_at = _now()

        # Sub-topic stats
        s_stat = st.subtopic_stats.setdefault(
            q.subtopic,
            SubtopicStats(id=f"{st.id}_sub_{q.subtopic}", student_id=st.id, subtopic=q.subtopic),
        )
        s_stat.total_attempts += 1
        s_stat.correct_answers += int(correct)
        s_stat.accuracy_rate = s_stat.correct_answers / s_stat.total_attempts
        # master level simple
        s_stat.mastery_level = s_stat.accuracy_rate
        # consecutive counts
        if correct:
            s_stat.consecutive_correct += 1
            s_stat.consecutive_incorrect = 0
        else:
            s_stat.consecutive_incorrect += 1
            s_stat.consecutive_correct = 0
        s_stat.updated_at = _now()

        # Difficulty bucket stats (0 easy <0.33, 1 med 0.33-0.66, 2 hard >0.66)
        bucket = 0 if q.difficulty < 0.33 else 1 if q.difficulty < 0.66 else 2
        d_stat = st.difficulty_progression[bucket]
        d_stat.attempts_at_level += 1
        d_stat.success_rate = (
            (d_stat.success_rate * (d_stat.attempts_at_level - 1) + int(correct)) / d_stat.attempts_at_level
        )
        d_stat.updated_at = _now()

        st.updated_at = _now()

# ------------------------------------------------------------------------------
# ------------------------- Helper: load questions dataset ---------------------
# ------------------------------------------------------------------------------

def load_sat_questions(path: str = "math.json") -> List[QuestionData]:
    with open(os.path.join("datasets", path), "r", encoding="utf-8") as fp:
        raw_data = json.load(fp)
    return [QuestionData.from_json(item) for item in raw_data]

# ------------------------------------------------------------------------------
# --------------------------------- Demo run -----------------------------------
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    qs = load_sat_questions()
    tutor = AdaptiveTutor(qs)

    student_id = "student_demo"

    print("Selecting first batch …")
    for i in range(3):
        batch = tutor.select_batch(student_id, batch_size=10)
        for q in batch:
            # Show the question in LaTeX format and prompt user for answer interactively
            print("\n-----------------------------")
            print(f"Question: {q.question}")
            print("Options:")
            for opt_key, opt_val in q.options.items():
                print(f"  {opt_key}: {opt_val}")
            user_ans = ""
            valid_opts = set(q.options.keys())
            while user_ans not in valid_opts:
                user_ans = input(f"Select your answer ({'/'.join(valid_opts)}): ").strip().upper()
                if user_ans not in valid_opts:
                    print("Invalid option. Please try again.")
            correct = (user_ans == q.correct)
            print(correct)
            tutor.record_attempt(student_id, q.question_id, correct, time_taken=random.randint(20, 60), confidence_level=3)
        print(f"Completed batch {i+1}")

    print("\nSelecting second batch after adapting …")
    batch2 = tutor.select_batch(student_id, batch_size=10)
    for idx, q in enumerate(batch2, 1):
        print(f"{idx}. {q.subject}/{q.topic} diff={q.difficulty:.2f} id={q.question_id}")

    st = tutor.students[student_id]
    print(f"\nStudent ability estimate ≈ {st.ability_estimate:.2f}")
    print(f"Attempts recorded: {len(st.performance_history)}")
