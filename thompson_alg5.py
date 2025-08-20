# Enhanced Thompson Sampling SAT-Math Tutor with Visualizations
# Jupyter Notebook Implementation

import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta as beta_dist
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Union
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# ------------------------------------------------------------------------------
# Core Classes (Enhanced from original)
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
    topic: str
    subtopic: str
    confidence_level: int
    batch_number: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)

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
    last_updated: datetime = field(default_factory=datetime.utcnow)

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
    created_at: datetime = field(default_factory=datetime.utcnow)

@dataclass
class Student:
    id: str
    performance_history: List[AttemptRecord] = field(default_factory=list)
    topic_stats: Dict[str, TopicStats] = field(default_factory=dict)
    subtopic_stats: Dict[str, SubtopicStats] = field(default_factory=dict)
    ability_estimate: float = 0.5
    ability_history: List[float] = field(default_factory=lambda: [0.5])
    batch_performance: List[float] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)

class ThompsonSampling:
    def __init__(self, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        self.alpha = float(alpha_prior)
        self.beta = float(beta_prior)
        self.history = [(self.alpha, self.beta)]  # Track evolution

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

class EnhancedAdaptiveTutor:
    def __init__(self, questions: List[QuestionData]):
        self.questions: Dict[str, QuestionData] = {q.question_id: q for q in questions}
        self.students: Dict[str, Student] = {}
        
        # Global bandits per context
        self.subject_bandits: Dict[str, ThompsonSampling] = {}
        self.topic_bandits: Dict[str, ThompsonSampling] = {}
        self.subtopic_bandits: Dict[str, ThompsonSampling] = {}
        
        # Selection tracking for analysis
        self.selection_history: List[Dict] = []
        self.batch_counter = 0

        for q in questions:
            self.subject_bandits.setdefault(q.subject, ThompsonSampling())
            self.topic_bandits.setdefault(q.topic, ThompsonSampling())
            self.subtopic_bandits.setdefault(q.subtopic, ThompsonSampling())

    def register_student(self, student_id: str):
        if student_id not in self.students:
            self.students[student_id] = Student(id=student_id)

    def select_batch(self, student_id: str, batch_size: int = 10) -> List[QuestionData]:
        self.register_student(student_id)
        student = self.students[student_id]
        self.batch_counter += 1

        # Compute scores for all questions
        scored_questions = []
        for q in self.questions.values():
            score_components = self._get_score_components(student, q)
            total_score = sum(score_components.values())
            
            scored_questions.append({
                'question': q,
                'total_score': total_score,
                'components': score_components
            })

        # Sort by score and add randomness
        scored_questions.sort(key=lambda x: x['total_score'], reverse=True)
        
        # Select top candidates with some randomness
        top_candidates = scored_questions[:batch_size * 3]
        weights = [item['total_score'] for item in top_candidates]
        
        selected_questions = []
        selected_ids = set()
        
        while len(selected_questions) < batch_size and top_candidates:
            # Weighted random selection
            if weights:
                idx = np.random.choice(len(top_candidates), p=np.array(weights)/np.sum(weights))
            else:
                idx = random.randint(0, len(top_candidates)-1)
            
            question_data = top_candidates[idx]
            q = question_data['question']
            
            if q.question_id not in selected_ids:
                selected_questions.append(q)
                selected_ids.add(q.question_id)
                
                # Record selection for analysis
                self.selection_history.append({
                    'batch': self.batch_counter,
                    'student_id': student_id,
                    'question_id': q.question_id,
                    'topic': q.topic,
                    'subtopic': q.subtopic,
                    'difficulty': q.difficulty,
                    'score_components': question_data['components']
                })
            
            # Remove selected item
            top_candidates.pop(idx)
            weights.pop(idx)
            
        return selected_questions

    def _get_score_components(self, student: Student, q: QuestionData) -> Dict[str, float]:
        """Get detailed score components for analysis."""
        # Bandit samples
        subj_sample = self.subject_bandits[q.subject].sample()
        topic_sample = self.topic_bandits[q.topic].sample()
        subtopic_sample = self.subtopic_bandits[q.subtopic].sample()
        
        # Performance-based components
        topic_stat = student.topic_stats.get(q.topic)
        sub_stat = student.subtopic_stats.get(q.subtopic)
        
        mastery_bonus = 0.0
        if sub_stat and sub_stat.mastery_level < 0.6:
            mastery_bonus = 0.3 * (1.0 - sub_stat.mastery_level)
        
        # Ability matching
        diff_match = 1.0 - abs(q.difficulty - student.ability_estimate)
        
        # Exploration bonus
        topic_attempts = topic_stat.total_attempts if topic_stat else 0
        sub_attempts = sub_stat.total_attempts if sub_stat else 0
        exploration_bonus = 0.15 / ((1 + topic_attempts) * (1 + sub_attempts))
        
        # Random element
        random_component = random.random() * 0.1
        
        return {
            'subject_bandit': 0.3 * subj_sample,
            'topic_bandit': 0.25 * topic_sample, 
            'subtopic_bandit': 0.25 * subtopic_sample,
            'mastery_bonus': mastery_bonus,
            'difficulty_match': 0.3 * diff_match,
            'exploration': exploration_bonus,
            'random': random_component
        }

    def record_attempt(self, student_id: str, question_id: str, correct: bool, 
                      time_taken: int, confidence_level: int):
        self.register_student(student_id)
        student = self.students[student_id]
        q = self.questions[question_id]

        # Reward calculation
        speed_norm = max(0.1, min(1.0, 60 / max(time_taken, 1)))
        conf_norm = confidence_level / 5.0
        reward = 0.6 * int(correct) + 0.2 * speed_norm + 0.2 * conf_norm

        # Update bandits
        self.subject_bandits[q.subject].update(reward)
        self.topic_bandits[q.topic].update(reward)
        self.subtopic_bandits[q.subtopic].update(reward)

        # Update student stats
        self._update_student_stats(student, q, correct, time_taken, confidence_level)

        # Update ability estimate
        lr = 0.05
        if correct:
            student.ability_estimate += lr * (q.difficulty - student.ability_estimate)
        else:
            student.ability_estimate -= lr * (q.difficulty - student.ability_estimate)
        
        student.ability_estimate = float(np.clip(student.ability_estimate, 0.0, 1.0))
        student.ability_history.append(student.ability_estimate)

    def _update_student_stats(self, student: Student, q: QuestionData, 
                            correct: bool, time_taken: int, confidence_level: int):
        # Record attempt
        attempt = AttemptRecord(
            id=f"att_{len(student.performance_history)+1}",
            student_id=student.id,
            question_id=q.question_id,
            timestamp=datetime.utcnow(),
            correct=correct,
            time_taken=time_taken,
            difficulty=q.difficulty,
            topic=q.topic,
            subtopic=q.subtopic,
            confidence_level=confidence_level,
            batch_number=self.batch_counter
        )
        student.performance_history.append(attempt)

        # Update topic stats
        topic_stat = student.topic_stats.setdefault(
            q.topic, TopicStats(id=f"{student.id}_top_{q.topic}", 
                              student_id=student.id, topic=q.topic)
        )
        topic_stat.total_attempts += 1
        topic_stat.correct_answers += int(correct)
        topic_stat.accuracy_rate = topic_stat.correct_answers / topic_stat.total_attempts
        
        # Update subtopic stats
        subtopic_stat = student.subtopic_stats.setdefault(
            q.subtopic, SubtopicStats(id=f"{student.id}_sub_{q.subtopic}",
                                    student_id=student.id, subtopic=q.subtopic)
        )
        subtopic_stat.total_attempts += 1
        subtopic_stat.correct_answers += int(correct)
        subtopic_stat.accuracy_rate = subtopic_stat.correct_answers / subtopic_stat.total_attempts
        subtopic_stat.mastery_level = subtopic_stat.accuracy_rate
        
        # Update consecutive counts
        if correct:
            subtopic_stat.consecutive_correct += 1
            subtopic_stat.consecutive_incorrect = 0
        else:
            subtopic_stat.consecutive_incorrect += 1
            subtopic_stat.consecutive_correct = 0

# ------------------------------------------------------------------------------
# Visualization Functions
# ------------------------------------------------------------------------------

def plot_bandit_posteriors(tutor: EnhancedAdaptiveTutor, student_id: str, figsize=(15, 10)):
    """Plot probability distributions of Thompson Sampling bandits."""
    student = tutor.students[student_id]
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f'Thompson Sampling Posterior Distributions - {student_id}', fontsize=16)
    
    x = np.linspace(0, 1, 1000)
    
    # Subject bandits
    ax = axes[0, 0]
    for subject, bandit in tutor.subject_bandits.items():
        if bandit.alpha > 1 or bandit.beta > 1:  # Only plot if updated
            y = beta_dist.pdf(x, bandit.alpha, bandit.beta)
            ax.plot(x, y, label=f'{subject} (α={bandit.alpha:.1f}, β={bandit.beta:.1f})')
    ax.set_title('Subject-Level Bandits')
    ax.set_xlabel('Success Probability')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Topic bandits (top 6 most explored)
    ax = axes[0, 1]
    topic_items = sorted(tutor.topic_bandits.items(), 
                        key=lambda x: x[1].alpha + x[1].beta, reverse=True)[:6]
    for topic, bandit in topic_items:
        if bandit.alpha > 1 or bandit.beta > 1:
            y = beta_dist.pdf(x, bandit.alpha, bandit.beta)
            ax.plot(x, y, label=f'{topic} (α={bandit.alpha:.1f}, β={bandit.beta:.1f})')
    ax.set_title('Topic-Level Bandits (Top 6)')
    ax.set_xlabel('Success Probability')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Subtopic bandits (top 6 most explored)
    ax = axes[1, 0]
    subtopic_items = sorted(tutor.subtopic_bandits.items(),
                           key=lambda x: x[1].alpha + x[1].beta, reverse=True)[:6]
    for subtopic, bandit in subtopic_items:
        if bandit.alpha > 1 or bandit.beta > 1:
            y = beta_dist.pdf(x, bandit.alpha, bandit.beta)
            ax.plot(x, y, label=f'{subtopic[:15]}... (α={bandit.alpha:.1f}, β={bandit.beta:.1f})')
    ax.set_title('Subtopic-Level Bandits (Top 6)')
    ax.set_xlabel('Success Probability')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Bandit evolution over time
    ax = axes[1, 1]
    for subject, bandit in tutor.subject_bandits.items():
        if len(bandit.history) > 1:
            means = [a/(a+b) for a, b in bandit.history]
            ax.plot(means, label=f'{subject}', marker='o', markersize=3)
    ax.set_title('Bandit Mean Evolution')
    ax.set_xlabel('Update Number')
    ax.set_ylabel('Estimated Success Probability')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_learning_performance(tutor: EnhancedAdaptiveTutor, student_id: str, figsize=(15, 8)):
    """Plot student learning performance over time."""
    student = tutor.students[student_id]
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f'Learning Performance Analytics - {student_id}', fontsize=16)
    
    # Ability estimate evolution
    ax = axes[0, 0]
    ax.plot(student.ability_history, marker='o', linewidth=2, markersize=4)
    ax.set_title('Estimated Ability Over Time')
    ax.set_xlabel('Question Number')
    ax.set_ylabel('Ability Estimate')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    # Accuracy by batch
    ax = axes[0, 1]
    if student.performance_history:
        df = pd.DataFrame([{
            'batch': record.batch_number,
            'correct': record.correct,
            'difficulty': record.difficulty
        } for record in student.performance_history])
        
        batch_accuracy = df.groupby('batch')['correct'].mean()
        ax.bar(batch_accuracy.index, batch_accuracy.values, alpha=0.7)
        ax.set_title('Accuracy by Batch')
        ax.set_xlabel('Batch Number')
        ax.set_ylabel('Accuracy Rate')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    # Topic mastery heatmap
    ax = axes[1, 0]
    if student.topic_stats:
        topics = list(student.topic_stats.keys())
        accuracies = [stat.accuracy_rate for stat in student.topic_stats.values()]
        attempts = [stat.total_attempts for stat in student.topic_stats.values()]
        
        # Create heatmap data
        heatmap_data = np.array([accuracies])
        im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax.set_xticks(range(len(topics)))
        ax.set_xticklabels(topics, rotation=45, ha='right')
        ax.set_yticks([])
        ax.set_title('Topic Mastery (Green=High, Red=Low)')
        
        # Add text annotations
        for i, (acc, att) in enumerate(zip(accuracies, attempts)):
            ax.text(i, 0, f'{acc:.2f}\n({att})', ha='center', va='center', 
                   fontsize=8, color='black' if acc > 0.5 else 'white')
    
    # Difficulty vs Performance scatter
    ax = axes[1, 1]
    if student.performance_history:
        difficulties = [record.difficulty for record in student.performance_history]
        correctness = [record.correct for record in student.performance_history]
        colors = ['green' if c else 'red' for c in correctness]
        
        ax.scatter(difficulties, [random.random()*0.1 + (0.9 if c else 0.1) 
                                 for c in correctness], c=colors, alpha=0.6)
        ax.axvline(student.ability_estimate, color='blue', linestyle='--', 
                  label=f'Current Ability: {student.ability_estimate:.2f}')
        ax.set_title('Question Difficulty vs Performance')
        ax.set_xlabel('Question Difficulty')
        ax.set_ylabel('Performance (Jittered)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.show()

def plot_selection_analysis(tutor: EnhancedAdaptiveTutor, student_id: str, figsize=(15, 10)):
    """Plot detailed selection analysis showing the balance of different factors."""
    if not tutor.selection_history:
        print("No selection history available")
        return
        
    # Filter for this student
    student_selections = [s for s in tutor.selection_history if s['student_id'] == student_id]
    if not student_selections:
        print(f"No selection history for student {student_id}")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(f'Question Selection Analysis - {student_id}', fontsize=16)
    
    # Selection components over batches
    ax = axes[0, 0]
    df = pd.DataFrame(student_selections)
    
    # Extract score components
    components_df = pd.json_normalize(df['score_components'])
    components_df['batch'] = df['batch']
    
    batch_means = components_df.groupby('batch').mean()
    for component in ['subject_bandit', 'topic_bandit', 'subtopic_bandit', 
                     'mastery_bonus', 'difficulty_match', 'exploration']:
        if component in batch_means.columns:
            ax.plot(batch_means.index, batch_means[component], marker='o', label=component)
    
    ax.set_title('Selection Component Evolution')
    ax.set_xlabel('Batch Number')
    ax.set_ylabel('Average Component Score')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Difficulty distribution over batches
    ax = axes[0, 1]
    for batch_num in df['batch'].unique():
        batch_data = df[df['batch'] == batch_num]
        ax.hist(batch_data['difficulty'], alpha=0.5, label=f'Batch {batch_num}', bins=10)
    ax.set_title('Question Difficulty Distribution by Batch')
    ax.set_xlabel('Difficulty')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Topic exploration over time
    ax = axes[0, 2]
    topic_counts = df.groupby(['batch', 'topic']).size().unstack(fill_value=0)
    topic_counts.plot(kind='bar', stacked=True, ax=ax)
    ax.set_title('Topic Distribution by Batch')
    ax.set_xlabel('Batch Number')
    ax.set_ylabel('Number of Questions')
    ax.legend(title='Topics', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)
    
    # Mastery vs Selection frequency
    ax = axes[1, 0]
    student = tutor.students[student_id]
    if student.subtopic_stats:
        subtopics = list(student.subtopic_stats.keys())
        mastery_levels = [stat.mastery_level for stat in student.subtopic_stats.values()]
        selection_counts = df['subtopic'].value_counts()
        
        plot_data = []
        for subtopic in subtopics:
            mastery = student.subtopic_stats[subtopic].mastery_level
            count = selection_counts.get(subtopic, 0)
            plot_data.append((mastery, count, subtopic))
        
        if plot_data:
            masteries, counts, labels = zip(*plot_data)
            scatter = ax.scatter(masteries, counts, alpha=0.7, s=50)
            ax.set_title('Mastery Level vs Selection Frequency')
            ax.set_xlabel('Mastery Level')
            ax.set_ylabel('Times Selected')
            ax.grid(True, alpha=0.3)
    
    # Exploration vs Exploitation balance
    ax = axes[1, 1]
    if 'exploration' in components_df.columns and 'difficulty_match' in components_df.columns:
        ax.scatter(components_df['exploration'], components_df['difficulty_match'], 
                  c=components_df['batch'], cmap='viridis', alpha=0.6)
        ax.set_title('Exploration vs Exploitation Balance')
        ax.set_xlabel('Exploration Score')
        ax.set_ylabel('Difficulty Match Score')
        colorbar = plt.colorbar(ax.collections[0], ax=ax)
        colorbar.set_label('Batch Number')
        ax.grid(True, alpha=0.3)
    
    # Question difficulty vs student ability over time
    ax = axes[1, 2]
    student = tutor.students[student_id]
    question_nums = list(range(len(df)))
    difficulties = df['difficulty'].tolist()
    
    # Get ability at time of selection (approximate)
    abilities_at_selection = []
    for i, row in df.iterrows():
        # Approximate ability at time of selection
        batch_num = row['batch']
        if batch_num <= len(student.ability_history):
            abilities_at_selection.append(student.ability_history[min(batch_num * 10, len(student.ability_history)-1)])
        else:
            abilities_at_selection.append(student.ability_estimate)
    
    ax.scatter(question_nums, difficulties, alpha=0.6, label='Selected Questions')
    ax.plot(question_nums, abilities_at_selection, color='red', linewidth=2, 
           label='Student Ability (approx)')
    ax.set_title('Question Difficulty vs Student Ability')
    ax.set_xlabel('Question Number')
    ax.set_ylabel('Difficulty / Ability')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------------------------
# Demo Data Generation
# ------------------------------------------------------------------------------

def generate_demo_questions(n_questions: int = 100) -> List[QuestionData]:
    """Generate demo SAT math questions for testing."""
    subjects = ['algebra', 'geometry', 'statistics', 'trigonometry']
    topics = {
        'algebra': ['linear_equations', 'quadratics', 'polynomials', 'systems'],
        'geometry': ['triangles', 'circles', 'coordinate_geometry', 'area_volume'],
        'statistics': ['probability', 'data_analysis', 'distributions', 'correlation'],
        'trigonometry': ['basic_trig', 'trig_identities', 'trig_equations', 'graphs']
    }
    
    questions = []
    for i in range(n_questions):
        subject = random.choice(subjects)
        topic = random.choice(topics[subject])
        subtopic = f"{topic}_advanced" if random.random() > 0.7 else f"{topic}_basic"
        
        # Generate difficulty based on topic complexity
        base_difficulty = {
            'algebra': 0.4, 'geometry': 0.5, 
            'statistics': 0.6, 'trigonometry': 0.7
        }[subject]
        difficulty = np.clip(np.random.normal(base_difficulty, 0.2), 0.1, 0.9)
        
        question = QuestionData(
            question_id=f"Q_{i+1:03d}",
            question=f"Sample {subject} question about {topic} (difficulty: {difficulty:.2f})",
            question_type="multiple_choice",
            subject=subject,
            topic=topic,
            subtopic=subtopic,
            difficulty=difficulty,
            options={"A": "Option A", "B": "Option B", "C": "Option C", "D": "Option D"},
            correct=random.choice(["A", "B", "C", "D"])
        )
        questions.append(question)
    
    return questions

def simulate_student_responses(tutor: EnhancedAdaptiveTutor, student_id: str, 
                             questions: List[QuestionData]) -> List[bool]:
    """Simulate realistic student responses based on ability and question difficulty."""
    student = tutor.students[student_id]
    responses = []
    
    for q in questions:
        # Probability of correct answer based on ability-difficulty match
        ability_factor = 1.0 - abs(q.difficulty - student.ability_estimate)
        base_prob = 0.3 + 0.6 * ability_factor  # 30% to 90% range
        
        # Add some noise and learning effect
        noise = random.uniform(-0.1, 0.1)
        learning_bonus = min(0.1, len(student.performance_history) * 0.002)  # Slight improvement over time
        
        success_prob = np.clip(base_prob + noise + learning_bonus, 0.1, 0.95)
        correct = random.random() < success_prob
        responses.append(correct)
    
    return responses

# ------------------------------------------------------------------------------
# Main Simulation and Visualization
# ------------------------------------------------------------------------------

def run_enhanced_simulation():
    """Run the enhanced tutoring simulation with comprehensive visualizations."""
    
    print("🎓 Enhanced Thompson Sampling SAT-Math Tutor")
    print("=" * 50)
    
    # Initialize
    random.seed(42)
    np.random.seed(42)
    
    # Generate demo questions
    print("📚 Generating demo questions...")
    questions = generate_demo_questions(150)
    print(f"Generated {len(questions)} questions across {len(set(q.subject for q in questions))} subjects")
    
    # Initialize tutor
    tutor = EnhancedAdaptiveTutor(questions)
    student_id = "demo_student"
    
    print(f"\n👨‍🎓 Starting simulation for {student_id}")
    
    # Run multiple batches
    n_batches = 5
    batch_size = 10
    
    for batch_num in range(1, n_batches + 1):
        print(f"\n📝 Batch {batch_num}/{n_batches}")
        
        # Select questions
        batch_questions = tutor.select_batch(student_id, batch_size)
        
        # Simulate responses
        responses = simulate_student_responses(tutor, student_id, batch_questions)
        
        # Record attempts
        for q, correct in zip(batch_questions, responses):
            time_taken = random.randint(30, 180)  # 30 seconds to 3 minutes
            confidence = random.randint(2, 5)  # Confidence level 2-5
            tutor.record_attempt(student_id, q.question_id, correct, time_taken, confidence)
        
        # Show batch results
        batch_accuracy = sum(responses) / len(responses)
        avg_difficulty = sum(q.difficulty for q in batch_questions) / len(batch_questions)
        print(f"   Accuracy: {batch_accuracy:.1%} | Avg Difficulty: {avg_difficulty:.2f}")
        
        # Update student's batch performance tracking
        tutor.students[student_id].batch_performance.append(batch_accuracy)
    
    # Final student stats
    student = tutor.students[student_id]
    total_questions = len(student.performance_history)
    overall_accuracy = sum(1 for r in student.performance_history if r.correct) / total_questions
    
    print(f"\n📊 Simulation Complete!")
    print(f"   Total Questions: {total_questions}")
    print(f"   Overall Accuracy: {overall_accuracy:.1%}")
    print(f"   Final Ability Estimate: {student.ability_estimate:.3f}")
    print(f"   Topics Explored: {len(student.topic_stats)}")
    print(f"   Subtopics Explored: {len(student.subtopic_stats)}")
    
    return tutor, student_id

def create_comprehensive_dashboard(tutor: EnhancedAdaptiveTutor, student_id: str):
    """Create a comprehensive learning analytics dashboard."""
    
    print("\n📈 Generating Comprehensive Learning Analytics Dashboard")
    print("=" * 55)
    
    # 1. Bandit Posteriors
    print("\n1. 🎯 Thompson Sampling Posterior Distributions")
    plot_bandit_posteriors(tutor, student_id, figsize=(16, 10))
    
    # 2. Learning Performance  
    print("\n2. 📚 Learning Performance Over Time")
    plot_learning_performance(tutor, student_id, figsize=(16, 10))
    
    # 3. Selection Analysis
    print("\n3. 🎲 Question Selection Analysis")
    plot_selection_analysis(tutor, student_id, figsize=(18, 12))
    
    # 4. Additional detailed analytics
    print("\n4. 🔍 Detailed Performance Analytics")
    plot_detailed_analytics(tutor, student_id, figsize=(18, 12))

def plot_detailed_analytics(tutor: EnhancedAdaptiveTutor, student_id: str, figsize=(18, 12)):
    """Plot additional detailed analytics."""
    student = tutor.students[student_id]
    
    fig, axes = plt.subplots(3, 3, figsize=figsize)
    fig.suptitle(f'Detailed Learning Analytics - {student_id}', fontsize=16)
    
    # 1. Response time vs accuracy
    ax = axes[0, 0]
    if student.performance_history:
        times = [r.time_taken for r in student.performance_history]
        correctness = [r.correct for r in student.performance_history]
        colors = ['green' if c else 'red' for c in correctness]
        
        ax.scatter(times, [1 if c else 0 for c in correctness], c=colors, alpha=0.6)
        ax.set_title('Response Time vs Correctness')
        ax.set_xlabel('Time Taken (seconds)')
        ax.set_ylabel('Correct (1) / Incorrect (0)')
        ax.grid(True, alpha=0.3)
    
    # 2. Difficulty progression
    ax = axes[0, 1]
    if student.performance_history:
        questions_order = range(len(student.performance_history))
        difficulties = [r.difficulty for r in student.performance_history]
        correctness = [r.correct for r in student.performance_history]
        
        colors = ['green' if c else 'red' for c in correctness]
        ax.scatter(questions_order, difficulties, c=colors, alpha=0.6)
        ax.plot(questions_order, [student.ability_history[min(i, len(student.ability_history)-1)] 
                                 for i in questions_order], 'blue', linewidth=2, label='Ability Estimate')
        ax.set_title('Question Difficulty vs Ability Over Time')
        ax.set_xlabel('Question Number')
        ax.set_ylabel('Difficulty')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 3. Topic mastery radar chart
    ax = axes[0, 2]
    if student.topic_stats:
        topics = list(student.topic_stats.keys())
        accuracies = [stat.accuracy_rate for stat in student.topic_stats.values()]
        attempts = [stat.total_attempts for stat in student.topic_stats.values()]
        
        # Create a simple bar chart instead of radar for simplicity
        bars = ax.bar(topics, accuracies, alpha=0.7)
        for i, (bar, att) in enumerate(zip(bars, attempts)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{att}', ha='center', va='bottom', fontsize=8)
        
        ax.set_title('Topic Mastery & Attempts')
        ax.set_ylabel('Accuracy Rate')
        ax.set_xticklabels(topics, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.1)
    
    # 4. Confidence vs Performance
    ax = axes[1, 0]
    if student.performance_history:
        confidence_levels = [r.confidence_level for r in student.performance_history]
        correctness = [r.correct for r in student.performance_history]
        
        # Group by confidence level
        conf_perf = defaultdict(list)
        for conf, corr in zip(confidence_levels, correctness):
            conf_perf[conf].append(corr)
        
        conf_levels = sorted(conf_perf.keys())
        avg_performance = [np.mean(conf_perf[c]) for c in conf_levels]
        counts = [len(conf_perf[c]) for c in conf_levels]
        
        bars = ax.bar(conf_levels, avg_performance, alpha=0.7)
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'n={count}', ha='center', va='bottom', fontsize=8)
        
        ax.set_title('Confidence Level vs Performance')
        ax.set_xlabel('Confidence Level')
        ax.set_ylabel('Average Performance')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.1)
    
    # 5. Learning velocity (improvement over time)
    ax = axes[1, 1]
    if len(student.ability_history) > 1:
        # Calculate moving average of ability changes
        window_size = 5
        velocities = []
        for i in range(window_size, len(student.ability_history)):
            recent_change = student.ability_history[i] - student.ability_history[i-window_size]
            velocities.append(recent_change)
        
        ax.plot(range(window_size, len(student.ability_history)), velocities, 
               linewidth=2, marker='o', markersize=3)
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax.set_title(f'Learning Velocity (Δ ability over {window_size} questions)')
        ax.set_xlabel('Question Number')
        ax.set_ylabel('Change in Ability')
        ax.grid(True, alpha=0.3)
    
    # 6. Error analysis by difficulty
    ax = axes[1, 2]
    if student.performance_history:
        # Bin questions by difficulty
        difficulty_bins = np.arange(0, 1.1, 0.2)
        bin_labels = [f'{difficulty_bins[i]:.1f}-{difficulty_bins[i+1]:.1f}' 
                     for i in range(len(difficulty_bins)-1)]
        
        binned_performance = [[] for _ in range(len(difficulty_bins)-1)]
        for record in student.performance_history:
            bin_idx = min(int(record.difficulty / 0.2), len(difficulty_bins)-2)
            binned_performance[bin_idx].append(record.correct)
        
        avg_performance = [np.mean(perf) if perf else 0 for perf in binned_performance]
        counts = [len(perf) for perf in binned_performance]
        
        bars = ax.bar(bin_labels, avg_performance, alpha=0.7)
        for bar, count in zip(bars, counts):
            if count > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'n={count}', ha='center', va='bottom', fontsize=8)
        
        ax.set_title('Performance by Difficulty Level')
        ax.set_xlabel('Difficulty Range')
        ax.set_ylabel('Average Performance')
        ax.set_xticklabels(bin_labels, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.1)
    
    # 7. Exploration vs Exploitation over time
    ax = axes[2, 0]
    if tutor.selection_history:
        student_selections = [s for s in tutor.selection_history if s['student_id'] == student_id]
        df = pd.DataFrame(student_selections)
        components_df = pd.json_normalize(df['score_components'])
        components_df['batch'] = df['batch']
        
        batch_exploration = components_df.groupby('batch')['exploration'].mean()
        batch_exploitation = components_df.groupby('batch')['difficulty_match'].mean()
        
        ax.plot(batch_exploration.index, batch_exploration.values, 
               'o-', label='Exploration', linewidth=2)
        ax.plot(batch_exploitation.index, batch_exploitation.values, 
               's-', label='Exploitation (Difficulty Match)', linewidth=2)
        ax.set_title('Exploration vs Exploitation Balance')
        ax.set_xlabel('Batch Number')
        ax.set_ylabel('Average Score Component')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 8. Subtopic mastery heatmap
    ax = axes[2, 1]
    if student.subtopic_stats:
        subtopics = list(student.subtopic_stats.keys())[:10]  # Top 10 most explored
        mastery_data = []
        attempt_data = []
        
        for subtopic in subtopics:
            stat = student.subtopic_stats[subtopic]
            mastery_data.append(stat.mastery_level)
            attempt_data.append(stat.total_attempts)
        
        # Create a 2-row heatmap: mastery and attempts
        heatmap_data = np.array([mastery_data, attempt_data])
        
        im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto')
        ax.set_xticks(range(len(subtopics)))
        ax.set_xticklabels([s[:15] + '...' if len(s) > 15 else s for s in subtopics], 
                          rotation=45, ha='right')
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Mastery', 'Attempts'])
        ax.set_title('Subtopic Mastery & Attempt Counts')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Value (Normalized)')
    
    # 9. Question selection diversity
    ax = axes[2, 2]
    if tutor.selection_history:
        student_selections = [s for s in tutor.selection_history if s['student_id'] == student_id]
        df = pd.DataFrame(student_selections)
        
        # Calculate diversity metrics per batch
        diversity_scores = []
        for batch_num in df['batch'].unique():
            batch_data = df[df['batch'] == batch_num]
            
            # Topic diversity (number of unique topics / total questions)
            topic_diversity = len(batch_data['topic'].unique()) / len(batch_data)
            
            # Difficulty spread (std of difficulties)
            diff_spread = batch_data['difficulty'].std()
            
            # Combined diversity score
            diversity_score = 0.6 * topic_diversity + 0.4 * min(diff_spread / 0.3, 1.0)
            diversity_scores.append(diversity_score)
        
        batches = sorted(df['batch'].unique())
        ax.plot(batches, diversity_scores, 'o-', linewidth=2, markersize=6)
        ax.set_title('Question Selection Diversity')
        ax.set_xlabel('Batch Number')
        ax.set_ylabel('Diversity Score (0-1)')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.show()

def print_summary_report(tutor: EnhancedAdaptiveTutor, student_id: str):
    """Print a comprehensive text summary of the student's learning journey."""
    student = tutor.students[student_id]
    
    print("\n" + "="*60)
    print("📋 COMPREHENSIVE LEARNING REPORT")
    print("="*60)
    
    print(f"\n👨‍🎓 Student: {student_id}")
    print(f"📅 Learning Period: {student.created_at.strftime('%Y-%m-%d')} to present")
    print(f"🎯 Current Ability Estimate: {student.ability_estimate:.3f}")
    
    # Overall performance
    total_questions = len(student.performance_history)
    if total_questions > 0:
        correct_answers = sum(1 for r in student.performance_history if r.correct)
        overall_accuracy = correct_answers / total_questions
        avg_time = np.mean([r.time_taken for r in student.performance_history])
        
        print(f"\n📊 OVERALL PERFORMANCE")
        print(f"   Total Questions Attempted: {total_questions}")
        print(f"   Overall Accuracy: {overall_accuracy:.1%}")
        print(f"   Average Response Time: {avg_time:.1f} seconds")
        
        # Ability progression
        initial_ability = student.ability_history[0]
        current_ability = student.ability_estimate
        improvement = current_ability - initial_ability
        
        print(f"\n📈 LEARNING PROGRESSION")
        print(f"   Initial Ability: {initial_ability:.3f}")
        print(f"   Current Ability: {current_ability:.3f}")
        print(f"   Total Improvement: {improvement:+.3f}")
        print(f"   Improvement Rate: {improvement/total_questions*100:+.2f} points per question")
    
    # Topic performance
    if student.topic_stats:
        print(f"\n🏆 TOPIC MASTERY")
        topic_performance = [(topic, stats.accuracy_rate, stats.total_attempts) 
                           for topic, stats in student.topic_stats.items()]
        topic_performance.sort(key=lambda x: x[1], reverse=True)  # Sort by accuracy
        
        for i, (topic, accuracy, attempts) in enumerate(topic_performance[:5], 1):
            status = "🥇" if accuracy >= 0.8 else "🥈" if accuracy >= 0.6 else "🥉"
            print(f"   {i}. {status} {topic}: {accuracy:.1%} ({attempts} attempts)")
    
    # Areas for improvement
    if student.subtopic_stats:
        print(f"\n🎯 AREAS FOR IMPROVEMENT")
        low_performance = [(subtopic, stats.mastery_level, stats.total_attempts)
                          for subtopic, stats in student.subtopic_stats.items()
                          if stats.mastery_level < 0.6 and stats.total_attempts >= 2]
        low_performance.sort(key=lambda x: x[1])  # Sort by mastery level
        
        if low_performance:
            for i, (subtopic, mastery, attempts) in enumerate(low_performance[:5], 1):
                print(f"   {i}. {subtopic}: {mastery:.1%} mastery ({attempts} attempts)")
        else:
            print("   🎉 No significant weaknesses detected!")
    
    # Bandit performance summary
    print(f"\n🎲 ADAPTIVE SYSTEM PERFORMANCE")
    active_bandits = [(name, bandit) for name, bandit in tutor.topic_bandits.items() 
                     if bandit.alpha + bandit.beta > 2]
    
    if active_bandits:
        print("   Most Successful Topics (by bandit confidence):")
        bandit_performance = [(name, bandit.mean, bandit.alpha + bandit.beta) 
                             for name, bandit in active_bandits]
        bandit_performance.sort(key=lambda x: x[1], reverse=True)
        
        for i, (topic, mean_success, total_evidence) in enumerate(bandit_performance[:3], 1):
            confidence = "High" if total_evidence > 10 else "Medium" if total_evidence > 5 else "Low"
            print(f"      {i}. {topic}: {mean_success:.1%} success rate ({confidence} confidence)")
    
    print(f"\n🔮 RECOMMENDATIONS")
    
    # Difficulty recommendations
    if student.performance_history:
        recent_performance = student.performance_history[-10:]  # Last 10 questions
        recent_accuracy = sum(1 for r in recent_performance if r.correct) / len(recent_performance)
        avg_recent_difficulty = np.mean([r.difficulty for r in recent_performance])
        
        if recent_accuracy > 0.8:
            print(f"   📈 Consider increasing difficulty (current: {avg_recent_difficulty:.2f})")
        elif recent_accuracy < 0.5:
            print(f"   📉 Consider decreasing difficulty (current: {avg_recent_difficulty:.2f})")
        else:
            print(f"   ✅ Current difficulty level is appropriate ({avg_recent_difficulty:.2f})")
    
    # Topic recommendations
    if student.topic_stats:
        unexplored_topics = set(tutor.topic_bandits.keys()) - set(student.topic_stats.keys())
        if unexplored_topics:
            print(f"   🗺️  Explore new topics: {', '.join(list(unexplored_topics)[:3])}")
        
        weak_topics = [topic for topic, stats in student.topic_stats.items() 
                      if stats.accuracy_rate < 0.6 and stats.total_attempts >= 3]
        if weak_topics:
            print(f"   💪 Focus on improvement: {', '.join(weak_topics[:3])}")
    
    print("="*60)

# Run the complete simulation
print("🚀 Starting Enhanced Thompson Sampling Tutoring System")
print("\nThis simulation will demonstrate:")
print("• Hierarchical Thompson Sampling for question selection")
print("• Adaptive difficulty matching to student ability") 
print("• Balance between exploration and exploitation")
print("• Comprehensive learning analytics and visualizations")

# Run simulation
tutor, student_id = run_enhanced_simulation()

# Create comprehensive dashboard
create_comprehensive_dashboard(tutor, student_id)

# Print summary report  
print_summary_report(tutor, student_id)

print(f"\n🎓 Simulation Complete! The system has successfully demonstrated:")
print(f"   ✅ Adaptive question selection using Thompson Sampling")
print(f"   ✅ Personalized difficulty matching")
print(f"   ✅ Comprehensive learning analytics")
print(f"   ✅ Balance between exploration of new topics and mastery consolidation")
print(f"\nThe visualizations above show how the system:")
print(f"   • Learns about topic performance through bandit posteriors")
print(f"   • Adapts to student ability in real-time")
print(f"   • Balances exploration vs exploitation")
print(f"   • Provides detailed learning insights")

# Example of how to access specific data
print(f"\n📊 Quick Access to Key Metrics:")
print(f"   Final ability estimate: {tutor.students[student_id].ability_estimate:.3f}")
print(f"   Questions attempted: {len(tutor.students[student_id].performance_history)}")
print(f"   Topics explored: {len(tutor.students[student_id].topic_stats)}")
print(f"   Overall accuracy: {sum(1 for r in tutor.students[student_id].performance_history if r.correct) / len(tutor.students[student_id].performance_history):.1%}")