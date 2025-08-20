import numpy as np 
from scipy.stats import beta 
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from matplotlib import pyplot as plt
import random 


@dataclass
class Question:
    id: str
    subject: str 
    topic: str 
    subtopic: str
    difficulty: float
    question_type: str
    expected_time: float 
    text: str 

@dataclass
class UserResponse:
    correct: bool 
    time_spent: float 
    confidence: float
    hints_used: int 


class ThompsonSampling:
    """Simple Bernoulli-bandit Thompson Sampling implementation."""

    def __init__(self, n_arms: int, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        self.n_arms = n_arms
        self.alpha = np.full(n_arms, alpha_prior, dtype=float)
        self.beta = np.full(n_arms, beta_prior, dtype=float)
        self.total_rewards = np.zeros(n_arms, dtype=float)
        self.total_pulls = np.zeros(n_arms, dtype=float)

    def select_arm(self) -> int:
        """Draw a sample from the Beta posterior of each arm and pick the best."""
        sampled_value = np.random.beta(self.alpha, self.beta)
        return int(np.argmax(sampled_value))

    def update(self, arm: int, reward: float) -> None:
        """Update posterior parameters given observed reward (0/1)."""
        self.total_rewards[arm] += reward
        self.total_pulls[arm] += 1
        # Posterior update for Beta-Bernoulli model
        self.alpha[arm] = self.total_rewards[arm] + 1
        self.beta[arm] = self.total_pulls[arm] - self.total_rewards[arm] + 1

    def get_estimate(self) -> np.ndarray:
        """Return the mean of each arm's Beta posterior (i.e., success probability estimate)."""
        return self.alpha / (self.alpha + self.beta)
    
    def parameters(self):
        return self.alpha, self.beta, self.n_arms


class HierarchicalThompsonSampling:
    def __init__(self, question_pool: List[Question]):
        self.question_pool = question_pool
        self.user_models = {}
        
    def initialize_user(self, user_id: str):
        """Initialize Thompson Sampling models for a new user"""
        self.user_models[user_id] = {
            'subject_bandits': {},
            'topic_bandits': {},
            'subtopic_bandits': {},
            'difficulty_bandits': {},
            'question_bandits': ThompsonSampling(len(self.question_pool)),
            'performance_history': [],
            'ability_estimate': 0.5
        }
        
        # Initialize bandits for each category
        subjects = set(q.subject for q in self.question_pool)
        topics = set(q.topic for q in self.question_pool)
        subtopics = set(q.subtopic for q in self.question_pool)
        
        for subject in subjects:
            self.user_models[user_id]['subject_bandits'][subject] = ThompsonSampling(1)
        for topic in topics:
            self.user_models[user_id]['topic_bandits'][topic] = ThompsonSampling(1)
        for subtopic in subtopics:
            self.user_models[user_id]['subtopic_bandits'][subtopic] = ThompsonSampling(1)
        
        # Difficulty levels (0.0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1.0)
        for i in range(5):
            self.user_models[user_id]['difficulty_bandits'][i] = ThompsonSampling(1)
    
    def select_question(self, user_id: str, constraints: Optional[Dict] = None) -> Question:
        """Select next question using hierarchical Thompson Sampling"""
        if user_id not in self.user_models:
            self.initialize_user(user_id)
        
        user_model = self.user_models[user_id]
        
        # First, select subject based on Thompson Sampling
        subject_scores = {}
        for subject, bandit in user_model['subject_bandits'].items():
            subject_scores[subject] = np.random.beta(bandit.alpha[0], bandit.beta[0])
        
        selected_subject = max(subject_scores, key=subject_scores.get)
        
        # Then select topic within that subject
        subject_topics = [q.topic for q in self.question_pool if q.subject == selected_subject]
        topic_scores = {}
        for topic in set(subject_topics):
            if topic in user_model['topic_bandits']:
                bandit = user_model['topic_bandits'][topic]
                topic_scores[topic] = np.random.beta(bandit.alpha[0], bandit.beta[0])
        
        if not topic_scores:
            # Fallback to any available topic
            available_topics = list(user_model['topic_bandits'].keys())
            selected_topic = random.choice(available_topics)
        else:
            selected_topic = max(topic_scores, key=topic_scores.get)
        
        # Select difficulty based on user's current ability
        ability = user_model['ability_estimate']
        difficulty_scores = {}
        for i in range(5):
            difficulty_center = (i + 0.5) / 5
            # Prefer difficulties close to user's ability level
            difficulty_preference = 1.0 - abs(difficulty_center - ability)
            bandit = user_model['difficulty_bandits'][i]
            sampled_value = np.random.beta(bandit.alpha[0], bandit.beta[0])
            difficulty_scores[i] = sampled_value * difficulty_preference
        
        selected_difficulty_bucket = max(difficulty_scores, key=difficulty_scores.get)
        difficulty_range = (selected_difficulty_bucket / 5, (selected_difficulty_bucket + 1) / 5)
        
        # Filter questions based on selections
        candidate_questions = [
            q for q in self.question_pool
            if q.subject == selected_subject
            and q.topic == selected_topic
            and difficulty_range[0] <= q.difficulty < difficulty_range[1]
        ]
        
        if not candidate_questions:
            # Fallback to any question in the selected subject
            candidate_questions = [q for q in self.question_pool if q.subject == selected_subject]
        
        if not candidate_questions:
            # Ultimate fallback
            candidate_questions = self.question_pool
        
        # Final selection using question-level Thompson Sampling
        question_indices = [self.question_pool.index(q) for q in candidate_questions]
        question_bandit = user_model['question_bandits']
        
        best_score = -1
        best_question = None
        
        for idx in question_indices:
            score = np.random.beta(question_bandit.alpha[idx], question_bandit.beta[idx])
            if score > best_score:
                best_score = score
                best_question = self.question_pool[idx]
        
        return best_question
    
    def update_user_model(self, user_id: str, question: Question, response: UserResponse):
        """Update user model based on response"""
        user_model = self.user_models[user_id]
        
        # Calculate multi-faceted reward
        reward = self.calculate_reward(question, response, user_model)
        
        # Update all relevant bandits
        user_model['subject_bandits'][question.subject].update(0, reward)
        user_model['topic_bandits'][question.topic].update(0, reward)
        
        # Initialize subtopic bandit if it doesn't exist
        if question.subtopic not in user_model['subtopic_bandits']:
            user_model['subtopic_bandits'][question.subtopic] = ThompsonSampling(1)
        user_model['subtopic_bandits'][question.subtopic].update(0, reward)
        
        # Fix difficulty bucket calculation to ensure it's within valid range
        difficulty_bucket = min(int(question.difficulty * 5), 4)  # Clamp to max bucket 4
        user_model['difficulty_bandits'][difficulty_bucket].update(0, reward)
        
        question_index = self.question_pool.index(question)
        user_model['question_bandits'].update(question_index, reward)
        
        # Update ability estimate
        self.update_ability_estimate(user_id, question, response)
        
        # Store performance history
        user_model['performance_history'].append({
            'question': question,
            'response': response,
            'reward': reward,
            'timestamp': len(user_model['performance_history'])
        })
    
    def calculate_reward(self, question: Question, response: UserResponse, user_model: Dict) -> float:
        """Calculate reward based on multiple factors"""
        # Base reward for correctness
        base_reward = 1.0 if response.correct else 0.0
        
        # Engagement factor (time spent vs expected time)
        engagement_factor = min(response.time_spent / question.expected_time, 2.0)
        
        # Difficulty appropriateness
        ability = user_model['ability_estimate']
        difficulty_match = 1.0 - abs(question.difficulty - ability)
        
        # Confidence factor
        confidence_factor = response.confidence
        
        # Hints penalty
        hints_penalty = max(0, 1.0 - response.hints_used * 0.1)
        
        # Combine all factors
        reward = (base_reward * 0.5 + 
                 engagement_factor * 0.2 + 
                 difficulty_match * 0.2 + 
                 confidence_factor * 0.1) * hints_penalty
        
        return np.clip(reward, 0, 1)
    
    def update_ability_estimate(self, user_id: str, question: Question, response: UserResponse):
        """Update user's estimated ability using a simple learning model"""
        user_model = self.user_models[user_id]
        current_ability = user_model['ability_estimate']
        
        # Simple ability update based on performance
        if response.correct:
            # If correct, move ability toward question difficulty
            target_ability = min(current_ability + 0.1, question.difficulty + 0.1)
        else:
            # If incorrect, move ability away from question difficulty
            target_ability = max(current_ability - 0.1, question.difficulty - 0.1)
        
        # Learning rate decay
        learning_rate = 0.1 / (1 + len(user_model['performance_history']) * 0.01)
        
        new_ability = current_ability + learning_rate * (target_ability - current_ability)
        user_model['ability_estimate'] = np.clip(new_ability, 0, 1)


def create_sample_questions() -> List[Question]:
    """
    Creates 100 realistic SAT Mathematics questions across different topics and difficulty levels.
    
    Returns:
        List[Question]: List of 100 SAT math questions
    """
    questions = []
    
    # Algebra questions (30 questions)
    algebra_questions = [
        # Linear equations and systems
        ("If 3x + 5 = 14, what is the value of x?", "algebra", "linear_equations", "one_variable", 1.2, "multiple_choice", 1.5),
        ("Solve for y: 2y - 7 = 3y + 4", "algebra", "linear_equations", "one_variable", 1.4, "multiple_choice", 2.0),
        ("If x - 3 = 2x + 1, then x = ?", "algebra", "linear_equations", "one_variable", 1.3, "multiple_choice", 1.8),
        ("What is the solution to 4(x - 2) = 3x + 5?", "algebra", "linear_equations", "multi_step", 1.6, "multiple_choice", 2.2),
        ("If 2x + 3y = 12 and x = 3, what is y?", "algebra", "systems_of_equations", "substitution", 1.5, "multiple_choice", 2.0),
        
        # Quadratic equations
        ("What are the solutions to x² - 5x + 6 = 0?", "algebra", "quadratics", "factoring", 2.1, "multiple_choice", 3.0),
        ("If x² + 4x - 5 = 0, what is the sum of the solutions?", "algebra", "quadratics", "properties", 2.3, "multiple_choice", 2.8),
        ("The equation x² - 6x + k = 0 has equal roots. What is k?", "algebra", "quadratics", "discriminant", 2.5, "multiple_choice", 3.5),
        ("What is the vertex of the parabola y = x² - 4x + 3?", "algebra", "quadratics", "vertex_form", 2.2, "multiple_choice", 3.2),
        ("If f(x) = x² + 2x - 8, what is f(-1)?", "algebra", "quadratics", "function_evaluation", 1.8, "multiple_choice", 2.5),
        
        # Functions and graphs
        ("What is the slope of the line passing through (2, 3) and (6, 7)?", "algebra", "functions", "slope", 1.7, "multiple_choice", 2.3),
        ("If f(x) = 3x - 2, what is f(4)?", "algebra", "functions", "function_evaluation", 1.3, "multiple_choice", 1.5),
        ("What is the y-intercept of y = -2x + 5?", "algebra", "functions", "intercepts", 1.4, "multiple_choice", 1.8),
        ("If g(x) = x² - 1 and h(x) = 2x, what is g(h(2))?", "algebra", "functions", "composition", 2.0, "multiple_choice", 2.8),
        ("The line y = mx + b passes through (0, 3) and (2, 7). What is m?", "algebra", "functions", "linear_functions", 1.6, "multiple_choice", 2.2),
        
        # Inequalities
        ("Solve: 3x - 5 > 7", "algebra", "inequalities", "linear", 1.5, "multiple_choice", 2.0),
        ("If -2x + 3 ≤ 9, what is the solution set?", "algebra", "inequalities", "linear", 1.7, "multiple_choice", 2.3),
        ("What values of x satisfy |x - 3| < 5?", "algebra", "inequalities", "absolute_value", 2.1, "multiple_choice", 2.8),
        ("If x² - 4 > 0, what are the possible values of x?", "algebra", "inequalities", "quadratic", 2.3, "multiple_choice", 3.2),
        ("Solve the compound inequality: -1 < 2x + 3 < 9", "algebra", "inequalities", "compound", 1.9, "multiple_choice", 2.6),
        
        # Polynomials and rational expressions
        ("Simplify: (x² - 4)/(x - 2)", "algebra", "rational_expressions", "simplification", 2.0, "multiple_choice", 2.5),
        ("What is (2x + 3)(x - 1)?", "algebra", "polynomials", "multiplication", 1.6, "multiple_choice", 2.0),
        ("Factor: x² - 9", "algebra", "polynomials", "factoring", 1.5, "multiple_choice", 1.8),
        ("If P(x) = x³ - 2x² + x - 2, what is P(2)?", "algebra", "polynomials", "evaluation", 1.8, "multiple_choice", 2.3),
        ("Simplify: (x² + 3x + 2)/(x + 1)", "algebra", "rational_expressions", "factoring", 2.2, "multiple_choice", 2.8),
        
        # Exponentials and logarithms
        ("If 2ˣ = 8, what is x?", "algebra", "exponentials", "solving", 1.4, "multiple_choice", 1.8),
        ("What is log₂(16)?", "algebra", "logarithms", "evaluation", 1.6, "multiple_choice", 2.0),
        ("If 3ˣ⁺¹ = 27, what is x?", "algebra", "exponentials", "properties", 1.8, "multiple_choice", 2.2),
        ("Solve: log₃(x) = 2", "algebra", "logarithms", "solving", 1.7, "multiple_choice", 2.1),
        ("If f(x) = 2^(x-1), what is f(4)?", "algebra", "exponentials", "function_evaluation", 1.5, "multiple_choice", 1.9),
    ]
    
    # Geometry questions (25 questions)
    geometry_questions = [
        # Basic geometry
        ("What is the area of a rectangle with length 8 and width 5?", "geometry", "area_perimeter", "rectangles", 1.2, "multiple_choice", 1.5),
        ("A circle has radius 6. What is its circumference?", "geometry", "circles", "circumference", 1.4, "multiple_choice", 2.0),
        ("What is the area of a triangle with base 10 and height 8?", "geometry", "area_perimeter", "triangles", 1.3, "multiple_choice", 1.8),
        ("The perimeter of a square is 24. What is its area?", "geometry", "area_perimeter", "squares", 1.6, "multiple_choice", 2.2),
        ("What is the volume of a cube with side length 4?", "geometry", "volume", "cubes", 1.5, "multiple_choice", 1.9),
        
        # Coordinate geometry
        ("What is the distance between points (1, 2) and (4, 6)?", "geometry", "coordinate_geometry", "distance_formula", 1.8, "multiple_choice", 2.5),
        ("What is the midpoint of the segment from (-2, 3) to (4, 7)?", "geometry", "coordinate_geometry", "midpoint_formula", 1.6, "multiple_choice", 2.1),
        ("A line passes through (0, 0) and (3, 4). What is its slope?", "geometry", "coordinate_geometry", "slope", 1.4, "multiple_choice", 1.8),
        ("What is the equation of a circle with center (2, -1) and radius 3?", "geometry", "coordinate_geometry", "circle_equations", 2.2, "multiple_choice", 3.0),
        ("The line 2x + 3y = 6 intersects the y-axis at what point?", "geometry", "coordinate_geometry", "intercepts", 1.7, "multiple_choice", 2.3),
        
        # Triangles and trigonometry
        ("In a right triangle, if one leg is 3 and the hypotenuse is 5, what is the other leg?", "geometry", "triangles", "pythagorean_theorem", 1.9, "multiple_choice", 2.5),
        ("What is sin(30°)?", "geometry", "trigonometry", "special_angles", 1.5, "multiple_choice", 1.8),
        ("In triangle ABC, if angle A = 60° and angle B = 70°, what is angle C?", "geometry", "triangles", "angle_sum", 1.3, "multiple_choice", 1.6),
        ("What is the area of a triangle with sides 3, 4, and 5?", "geometry", "triangles", "herons_formula", 2.0, "multiple_choice", 2.8),
        ("If cos(θ) = 3/5, what is sin(θ) if θ is acute?", "geometry", "trigonometry", "trig_identities", 2.3, "multiple_choice", 3.2),
        
        # Advanced geometry
        ("A regular hexagon has side length 6. What is its area?", "geometry", "polygons", "regular_polygons", 2.5, "multiple_choice", 3.5),
        ("What is the surface area of a cylinder with radius 3 and height 8?", "geometry", "surface_area", "cylinders", 2.2, "multiple_choice", 3.0),
        ("A cone has radius 4 and height 3. What is its volume?", "geometry", "volume", "cones", 2.1, "multiple_choice", 2.8),
        ("What is the area of a sector with central angle 60° in a circle of radius 6?", "geometry", "circles", "sectors", 2.4, "multiple_choice", 3.3),
        ("Two similar triangles have a ratio of 2:3. If the smaller has area 8, what is the area of the larger?", "geometry", "similarity", "area_ratios", 2.3, "multiple_choice", 3.1),
        
        # More geometry
        ("What is the diagonal of a rectangle with dimensions 6 by 8?", "geometry", "coordinate_geometry", "distance_formula", 1.8, "multiple_choice", 2.4),
        ("A parallelogram has base 12 and height 5. What is its area?", "geometry", "area_perimeter", "parallelograms", 1.4, "multiple_choice", 1.9),
        ("What is the volume of a sphere with radius 3?", "geometry", "volume", "spheres", 2.0, "multiple_choice", 2.6),
        ("An isosceles triangle has two sides of length 5 and base angle 70°. What is the vertex angle?", "geometry", "triangles", "isosceles", 2.2, "multiple_choice", 2.9),
        ("What is the area of a rhombus with diagonals 8 and 6?", "geometry", "area_perimeter", "rhombus", 2.1, "multiple_choice", 2.7),
    ]
    
    # Data Analysis and Statistics (20 questions)
    stats_questions = [
        # Basic statistics
        ("What is the mean of 2, 4, 6, 8, 10?", "statistics", "measures_of_center", "mean", 1.2, "multiple_choice", 1.5),
        ("What is the median of 1, 3, 5, 7, 9, 11?", "statistics", "measures_of_center", "median", 1.3, "multiple_choice", 1.7),
        ("Find the mode of: 2, 3, 3, 4, 5, 5, 5, 6", "statistics", "measures_of_center", "mode", 1.4, "multiple_choice", 1.8),
        ("What is the range of 12, 15, 18, 21, 24?", "statistics", "measures_of_spread", "range", 1.3, "multiple_choice", 1.6),
        ("Calculate the standard deviation of 2, 4, 6, 8", "statistics", "measures_of_spread", "standard_deviation", 2.3, "multiple_choice", 3.2),
        
        # Probability
        ("What is the probability of rolling a 3 on a fair six-sided die?", "statistics", "probability", "simple_events", 1.2, "multiple_choice", 1.4),
        ("A bag contains 3 red and 7 blue marbles. What's the probability of drawing red?", "statistics", "probability", "simple_events", 1.4, "multiple_choice", 1.8),
        ("Two coins are flipped. What's the probability both are heads?", "statistics", "probability", "independent_events", 1.6, "multiple_choice", 2.0),
        ("What's the probability of drawing an ace from a standard deck?", "statistics", "probability", "simple_events", 1.3, "multiple_choice", 1.6),
        ("If P(A) = 0.3 and P(B) = 0.4, what is P(A or B) if A and B are mutually exclusive?", "statistics", "probability", "mutually_exclusive", 2.1, "multiple_choice", 2.8),
        
        # Data interpretation
        ("A scatter plot shows positive correlation. What does this mean?", "statistics", "data_interpretation", "correlation", 1.7, "multiple_choice", 2.2),
        ("In a box plot, what does the median represent?", "statistics", "data_interpretation", "box_plots", 1.5, "multiple_choice", 1.9),
        ("A histogram shows data is skewed right. Where is the mean relative to median?", "statistics", "data_interpretation", "histograms", 2.0, "multiple_choice", 2.6),
        ("What percentage of data falls within one standard deviation in a normal distribution?", "statistics", "normal_distribution", "empirical_rule", 1.8, "multiple_choice", 2.3),
        ("If a z-score is 2, how many standard deviations is the value from the mean?", "statistics", "normal_distribution", "z_scores", 1.6, "multiple_choice", 2.1),
        
        # More advanced statistics
        ("A sample of 100 has mean 50 and standard deviation 10. What is the standard error?", "statistics", "sampling", "standard_error", 2.2, "multiple_choice", 2.9),
        ("In a regression line y = 2x + 3, what is the slope?", "statistics", "regression", "linear_regression", 1.4, "multiple_choice", 1.7),
        ("What is the correlation coefficient range?", "statistics", "correlation", "correlation_coefficient", 1.6, "multiple_choice", 2.0),
        ("A confidence interval is (45, 55). What is the margin of error?", "statistics", "confidence_intervals", "margin_of_error", 1.9, "multiple_choice", 2.5),
        ("If sample size increases, what happens to standard error?", "statistics", "sampling", "sample_size_effects", 2.0, "multiple_choice", 2.4),
    ]
    
    # Advanced Topics (15 questions)
    advanced_questions = [
        # Complex numbers and advanced algebra
        ("What is i² where i is the imaginary unit?", "advanced", "complex_numbers", 1.7, "multiple_choice", 2.0),
        ("Simplify: (2 + 3i) + (1 - 2i)", "advanced", "complex_numbers", 1.9, "multiple_choice", 2.3),
        ("What is the sum of an infinite geometric series with first term 3 and ratio 1/2?", "advanced", "series", 2.4, "multiple_choice", 3.2),
        ("Evaluate: lim(x→2) (x² - 4)/(x - 2)", "advanced", "limits", 2.6, "multiple_choice", 3.5),
        ("What is the derivative of f(x) = x³ + 2x?", "advanced", "calculus", 2.2, "multiple_choice", 2.8),
        
        # Matrices and vectors
        ("What is the determinant of [[2, 3], [1, 4]]?", "advanced", "matrices", 2.1, "multiple_choice", 2.7),
        ("Multiply matrices: [[1, 2]] × [[3], [4]]", "advanced", "matrices", 2.0, "multiple_choice", 2.6),
        ("What is the magnitude of vector (3, 4)?", "advanced", "vectors", 1.8, "multiple_choice", 2.2),
        ("Find the dot product of (1, 2) and (3, 4)", "advanced", "vectors", 1.9, "multiple_choice", 2.4),
        ("What is the inverse of matrix [[1, 2], [0, 1]]?", "advanced", "matrices", 2.5, "multiple_choice", 3.3),
        
        # Additional advanced topics
        ("What is the period of f(x) = sin(2x)?", "advanced", "trigonometry", 2.0, "multiple_choice", 2.5),
        ("Solve: e^x = 5", "advanced", "exponentials", 2.1, "multiple_choice", 2.7),
        ("What is the area under y = x² from x = 0 to x = 2?", "advanced", "integration", 2.7, "multiple_choice", 3.8),
        ("Find the critical points of f(x) = x³ - 3x", "advanced", "calculus", 2.5, "multiple_choice", 3.4),
        ("What is the sum of the series 1 + 1/2 + 1/4 + 1/8 + ...?", "advanced", "series", 2.3, "multiple_choice", 3.0),
    ]
    
    # Word Problems (10 questions)
    word_problems = [
        ("A car travels 240 miles in 4 hours. What is its average speed?", "word_problems", "rate_problems", 1.5, "multiple_choice", 2.0),
        ("John has $500. He spends 20% on food. How much does he have left?", "word_problems", "percent_problems", 1.4, "multiple_choice", 1.8),
        ("A recipe for 4 people uses 2 cups of flour. How much for 6 people?", "word_problems", "proportion", 1.6, "multiple_choice", 2.1),
        ("An item costs $80 after a 20% discount. What was the original price?", "word_problems", "percent_problems", 2.0, "multiple_choice", 2.8),
        ("Two trains leave stations 300 miles apart at same time. One travels at 60 mph, other at 90 mph. When do they meet?", "word_problems", "rate_problems", 2.4, "multiple_choice", 3.5),
        ("A rectangular garden is twice as long as it is wide. If perimeter is 36 feet, what are dimensions?", "word_problems", "geometry_word", 2.2, "multiple_choice", 3.0),
        ("An investment of $1000 grows to $1200 in 2 years. What is the annual interest rate?", "word_problems", "interest_problems", 2.1, "multiple_choice", 2.9),
        ("A tank can be filled in 6 hours by pipe A and 8 hours by pipe B. How long if both pipes work together?", "word_problems", "work_problems", 2.5, "multiple_choice", 3.4),
        ("The sum of two consecutive integers is 47. What are the integers?", "word_problems", "number_problems", 1.7, "multiple_choice", 2.3),
        ("A ladder leans against a wall. The base is 8 feet from wall, ladder is 17 feet long. How high up the wall?", "word_problems", "geometry_word", 1.9, "multiple_choice", 2.6),
    ]
    
    # Combine all question categories
    all_question_data = (
        algebra_questions + geometry_questions + 
        stats_questions + advanced_questions + word_problems
    )
    
    # Create Question objects
    for i, data in enumerate(all_question_data):
        if len(data) == 7:
            question_text, subject, topic, subtopic, difficulty, q_type, time = data
        elif len(data) == 6:
            question_text, subject, topic, difficulty, q_type, time = data
            subtopic = topic  # default subtopic when not provided
        else:
            raise ValueError("Invalid question tuple length; expected 6 or 7 elements.")
        
        questions.append(Question(
            id=f"SAT_MATH_{i+1:03d}",
            subject=subject,
            topic=topic,
            subtopic=subtopic,
            difficulty=difficulty,
            question_type=q_type,
            expected_time=time,
            text=question_text
        ))
    
    return questions


# Simulation
def simulate_learning_session():
    """Simulate a learning session"""
    questions = create_sample_questions()
    system = HierarchicalThompsonSampling(questions)
    
    user_id = "student_123"
    n_questions = 100
    
    print(f"Starting learning session for {user_id}")
    print(f"Question pool size: {len(questions)}")
    
    for i in range(n_questions):
        # Select question
        question = system.select_question(user_id)
        
        # Simulate user response (you would get this from actual user interaction)
        # For simulation, make performance dependent on question difficulty vs user ability
        if user_id in system.user_models:
            user_ability = system.user_models[user_id]['ability_estimate']
        else:
            user_ability = 0.5
        
        success_prob = max(0.1, 1.0 - abs(question.difficulty - user_ability))
        correct = random.random() < success_prob
        
        response = UserResponse(
            correct=correct,
            time_spent=random.uniform(15, 60),
            confidence=random.uniform(0.3, 1.0),
            hints_used=random.randint(0, 2)
        )
        
        # Update system
        system.update_user_model(user_id, question, response)
        
        # Print progress
        if i % 10 == 0:
            ability = system.user_models[user_id]['ability_estimate']
            print(f"Question {i+1}: {question.subject} - {question.topic} "
                  f"(Difficulty: {question.difficulty:.2f}) - "
                  f"{'Correct' if correct else 'Incorrect'} - "
                  f"User ability: {ability:.2f}")
    
    # Final summary
    final_ability = system.user_models[user_id]['ability_estimate']
    performance_history = system.user_models[user_id]['performance_history']
    accuracy = sum(1 for p in performance_history if p['response'].correct) / len(performance_history)
    
    print(f"\nFinal Results:")
    print(f"User ability estimate: {final_ability:.2f}")
    print(f"Overall accuracy: {accuracy:.2f}")
    print(f"Total questions answered: {len(performance_history)}")



if __name__ == "__main__":  
    simulate_learning_session()