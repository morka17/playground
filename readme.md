# Key Decision Factors in Question Batch Selection

The Enhanced Thompson Sampling SAT-Math Tutor uses a sophisticated multi-factor scoring system to select the next batch of questions. Here are the key decisions that influence selection:

## 1. **Thompson Sampling Bandits (75% of total score)**

### Hierarchical Bandit Structure:
- **Subject-level bandits** (30% weight): Track success rates for algebra, geometry, statistics, trigonometry
- **Topic-level bandits** (25% weight): Track performance within each subject (e.g., linear_equations, triangles)  
- **Subtopic-level bandits** (25% weight): Most granular level tracking (e.g., linear_equations_basic, triangles_advanced)

### How it works:
```python
subj_sample = self.subject_bandits[q.subject].sample()
topic_sample = self.topic_bandits[q.topic].sample()
subtopic_sample = self.subtopic_bandits[q.subtopic].sample()
```

Each bandit maintains Beta distributions that are updated based on student success:
- **Alpha parameter**: Increases with successful attempts (weighted by speed + confidence)
- **Beta parameter**: Increases with unsuccessful attempts
- **Sampling**: Questions from higher-performing bandits get higher selection probability

## 2. **Mastery-Based Prioritization**

### Mastery Bonus System:
- Questions from subtopics with **mastery < 60%** get prioritized
- Bonus score: `0.3 * (1.0 - mastery_level)`
- **Purpose**: Focus on areas needing improvement rather than already-mastered content

```python
if sub_stat and sub_stat.mastery_level < 0.6:
    mastery_bonus = 0.3 * (1.0 - sub_stat.mastery_level)
```

## 3. **Adaptive Difficulty Matching (30% weight)**

### Ability-Difficulty Alignment:
- Questions with difficulty closest to student's estimated ability get higher scores
- Score: `1.0 - abs(question_difficulty - student_ability_estimate)`
- **Goal**: Maintain optimal challenge level (not too easy, not too hard)

### Dynamic Ability Estimation:
- Updates after each question based on performance
- Increases toward question difficulty if answered correctly
- Decreases away from question difficulty if answered incorrectly

## 4. **Exploration Incentives**

### Anti-Repetition Mechanism:
- Bonus for less-explored topics/subtopics
- Formula: `0.15 / ((1 + topic_attempts) * (1 + subtopic_attempts))`
- **Prevents**: Getting stuck in narrow content areas
- **Ensures**: Broad curriculum coverage

## 5. **Multi-Dimensional Success Reward**

### Composite Reward Function (affects future selections):
```python
reward = 0.6 * correctness + 0.2 * speed_factor + 0.2 * confidence_factor
```

- **60%** based on correctness
- **20%** based on response speed (faster = better)
- **20%** based on student confidence level (1-5 scale)

## 6. **Selection Algorithm Process**

### Two-Stage Selection:
1. **Scoring Phase**: Every question gets a composite score
2. **Weighted Sampling**: Top candidates selected with probabilistic weighting

### Smart Candidate Pool:
- Considers top `batch_size × 3` highest-scoring questions
- Uses weighted random selection to introduce beneficial randomness
- Prevents deterministic selection patterns

## 7. **Historical Context Factors**

### Batch-Level Tracking:
- Questions selected are tagged with batch numbers
- System can analyze selection patterns over time
- Influences future exploration vs exploitation balance

### Student Performance History:
- Recent performance affects ability estimate
- Consecutive correct/incorrect streaks influence mastery calculations
- Long-term trends inform difficulty adjustments

## 8. **Randomization Component (10% weight)**

### Controlled Randomness:
- Small random component prevents over-deterministic behavior
- Helps with exploration of edge cases
- Ensures some unpredictability in selection patterns

## **Selection Priority Hierarchy**

1. **Primary**: Thompson Sampling confidence (which topics are working well)
2. **Secondary**: Student's current ability level and mastery gaps  
3. **Tertiary**: Exploration needs and content diversity
4. **Final**: Randomization for robustness

## **Real-Time Adaptation**

The system continuously adapts because:
- **Bandits update** after every question attempt
- **Student ability estimate updates** based on performance
- **Mastery levels recalculate** with new data
- **Selection weights evolve** as more data is collected

This multi-layered approach ensures that question selection is simultaneously:
- **Data-driven** (Thompson Sampling)
- **Personalized** (ability matching)  
- **Comprehensive** (exploration bonuses)
- **Adaptive** (continuous updates)
- **Balanced** (multiple competing objectives)

The result is a sophisticated adaptive tutoring system that learns both about content effectiveness and individual student needs in real-time.