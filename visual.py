"""
visual.py - Subject-based Visualization Functions for Enhanced Thompson Sampling SAT-Math Tutor
"""

import random
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# ------------------------------------------------------------------------------
# Subject-focused Visualization Functions
# ------------------------------------------------------------------------------

def plot_subject_bandit_posteriors(analyzer, student, subject: str, figsize=(15, 10)):
    """Plot probability distributions of Thompson Sampling bandits for a specific subject."""

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f'Thompson Sampling Posteriors - {subject.title()} - {student.id}', fontsize=16)
    
    x = np.linspace(0, 1, 1000)
    
    # Subject bandit (single plot for the selected subject)
    ax = axes[0, 0]
    if subject in student.subject_bandits:
        bandit = student.subject_bandits[subject]
        if bandit.alpha > 1 or bandit.beta > 1:
            y = beta_dist.pdf(x, bandit.alpha, bandit.beta)
            ax.plot(x, y, linewidth=3, label=f'{subject} (α={bandit.alpha:.1f}, β={bandit.beta:.1f})')
            ax.fill_between(x, y, alpha=0.3)
    ax.set_title(f'{subject.title()} Subject Bandit')
    ax.set_xlabel('Success Probability')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Topic bandits for this subject
    ax = axes[0, 1]
    subject_topics = [(key, bandit) for key, bandit in student.topic_bandits.items() 
                     if key[0] == subject and (bandit.alpha > 1 or bandit.beta > 1)]
    subject_topics.sort(key=lambda x: x[1].alpha + x[1].beta, reverse=True)
    
    for (subj, topic), bandit in subject_topics[:6]:  # Top 6 most explored
        y = beta_dist.pdf(x, bandit.alpha, bandit.beta)
        ax.plot(x, y, label=f'{topic} (α={bandit.alpha:.1f}, β={bandit.beta:.1f})')
    ax.set_title(f'{subject.title()} - Topic Bandits')
    ax.set_xlabel('Success Probability')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Subtopic bandits for this subject
    ax = axes[1, 0]
    subject_subtopics = [(key, bandit) for key, bandit in student.subtopic_bandits.items() 
                        if key[0] == subject and (bandit.alpha > 1 or bandit.beta > 1)]
    subject_subtopics.sort(key=lambda x: x[1].alpha + x[1].beta, reverse=True)
    
    for (subj, topic, subtopic), bandit in subject_subtopics[:6]:  # Top 6 most explored
        y = beta_dist.pdf(x, bandit.alpha, bandit.beta)
        label = f'{subtopic[:20]}...' if len(subtopic) > 20 else subtopic
        ax.plot(x, y, label=f'{label} (α={bandit.alpha:.1f}, β={bandit.beta:.1f})')
    ax.set_title(f'{subject.title()} - Subtopic Bandits')
    ax.set_xlabel('Success Probability')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Bandit evolution over time for this subject
    ax = axes[1, 1]
    if subject in student.subject_bandits and len(student.subject_bandits[subject].history) > 1:
        bandit = student.subject_bandits[subject]
        means = [a/(a+b) for a, b in bandit.history]
        confidence_intervals = []
        
        for a, b in bandit.history:
            # 95% confidence interval for beta distribution
            mean = a / (a + b)
            var = (a * b) / ((a + b)**2 * (a + b + 1))
            std = np.sqrt(var)
            confidence_intervals.append((mean - 1.96*std, mean + 1.96*std))
        
        lower_bounds, upper_bounds = zip(*confidence_intervals)
        
        ax.plot(means, marker='o', linewidth=2, markersize=4, label=f'{subject} Mean')
        ax.fill_between(range(len(means)), lower_bounds, upper_bounds, alpha=0.3, label='95% CI')
        ax.set_title(f'{subject.title()} - Bandit Evolution')
        ax.set_xlabel('Update Number')
        ax.set_ylabel('Estimated Success Probability')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.show()

def plot_subject_learning_performance(analyzer, student, subject: str, figsize=(15, 10)):
    """Plot student learning performance over time for a specific subject."""
    
    
    subject_attempts = [r for r in student.performance_history if r.subject == subject]
    
    if not subject_attempts:
        print(f"❌ No attempts found for {subject}")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f'{subject.title()} Learning Performance - {student.id}', fontsize=16)
    
    # Subject ability evolution
    ax = axes[0, 0]
    if subject in student.ability_history and len(student.ability_history[subject]) > 1:
        ability_history = student.ability_history[subject]
        ax.plot(ability_history, marker='o', linewidth=2, markersize=4, color='blue')
        ax.set_title(f'{subject.title()} - Ability Evolution')
        ax.set_xlabel('Question Number')
        ax.set_ylabel('Estimated Ability')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        # Add trend line
        if len(ability_history) > 5:
            z = np.polyfit(range(len(ability_history)), ability_history, 1)
            p = np.poly1d(z)
            ax.plot(range(len(ability_history)), p(range(len(ability_history))), 
                   "--", alpha=0.8, color='red', label=f'Trend')
            ax.legend()
    
    # Accuracy over time (rolling average)
    ax = axes[0, 1]
    if len(subject_attempts) > 5:
        window_size = min(10, len(subject_attempts) // 5)  # Adaptive window size
        accuracies = [1 if attempt.correct else 0 for attempt in subject_attempts]
        rolling_accuracy = pd.Series(accuracies).rolling(window=window_size, min_periods=1).mean()
        
        ax.plot(range(len(subject_attempts)), rolling_accuracy, linewidth=2, color='green')
        ax.scatter(range(len(subject_attempts)), accuracies, alpha=0.3, s=20)
        ax.set_title(f'{subject.title()} - Accuracy Over Time')
        ax.set_xlabel('Question Number')
        ax.set_ylabel('Accuracy (Rolling Average)')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    # Topic mastery heatmap for this subject
    ax = axes[1, 0]
    subject_topic_stats = {key: stats for key, stats in student.topic_stats.items() 
                          if key[0] == subject}
    
    if subject_topic_stats:
        topics = [key[1] for key in subject_topic_stats.keys()]
        accuracies = [stats.accuracy_rate for stats in subject_topic_stats.values()]
        attempts = [stats.total_attempts for stats in subject_topic_stats.values()]
        mastery_levels = [stats.mastery_level for stats in subject_topic_stats.values()]
        
        # Create heatmap data
        heatmap_data = np.array([mastery_levels])
        im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax.set_xticks(range(len(topics)))
        ax.set_xticklabels(topics, rotation=45, ha='right')
        ax.set_yticks([])
        ax.set_title(f'{subject.title()} - Topic Mastery Levels')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Mastery Level')
        
        # Add text annotations
        for i, (acc, att, mastery) in enumerate(zip(accuracies, attempts, mastery_levels)):
            color = 'black' if mastery > 0.5 else 'white'
            ax.text(i, 0, f'{mastery:.2f}\n({att} att)', ha='center', va='center', 
                   fontsize=8, color=color, weight='bold')
    
    # Question difficulty vs performance for this subject
    ax = axes[1, 1]
    difficulties = [attempt.difficulty for attempt in subject_attempts]
    correctness = [attempt.correct for attempt in subject_attempts]
    time_taken = [attempt.time_taken for attempt in subject_attempts]
    
    # Create scatter plot with color representing time taken
    scatter = ax.scatter(difficulties, [1 if c else 0 for c in correctness], 
                        c=time_taken, cmap='viridis', alpha=0.7, s=50)
    
    # Add current ability line
    current_ability = student.subject_abilities.get(subject, 0.5)
    ax.axvline(current_ability, color='red', linestyle='--', linewidth=2,
              label=f'Current Ability: {current_ability:.2f}')
    
    ax.set_title(f'{subject.title()} - Difficulty vs Performance')
    ax.set_xlabel('Question Difficulty')
    ax.set_ylabel('Performance (0=Wrong, 1=Correct)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)
    
    # Add colorbar for time taken
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Time Taken (seconds)')
    
    plt.tight_layout()
    plt.show()

def plot_subject_topic_breakdown(analyzer, student, subject: str, figsize=(12, 8)):
    """Plot detailed topic breakdown for a specific subject."""
    
    subject_topic_stats = {key: stats for key, stats in student.topic_stats.items() 
                          if key[0] == subject}
    
    if not subject_topic_stats:
        print(f"❌ No topic data found for {subject}")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f'{subject.title()} - Topic Analysis - {student.id}', fontsize=16)
    
    topics = [key[1] for key in subject_topic_stats.keys()]
    stats_list = list(subject_topic_stats.values())
    
    # Topic accuracy comparison
    ax = axes[0, 0]
    accuracies = [stats.accuracy_rate for stats in stats_list]
    bars = ax.bar(topics, accuracies, color=plt.cm.RdYlGn([acc for acc in accuracies]))
    ax.set_title('Accuracy by Topic')
    ax.set_ylabel('Accuracy Rate')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
               f'{acc:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # Topic attempts comparison
    ax = axes[0, 1]
    attempts = [stats.total_attempts for stats in stats_list]
    bars = ax.bar(topics, attempts, color='skyblue', alpha=0.7)
    ax.set_title('Questions Attempted by Topic')
    ax.set_ylabel('Number of Attempts')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, att in zip(bars, attempts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
               f'{att}', ha='center', va='bottom', fontweight='bold')
    
    # Mastery level radar chart
    ax = axes[1, 0]
    mastery_levels = [stats.mastery_level for stats in stats_list]
    
    if len(topics) >= 3:  # Only create radar chart if we have enough topics
        angles = np.linspace(0, 2 * np.pi, len(topics), endpoint=False).tolist()
        mastery_levels += mastery_levels[:1]  # Complete the circle
        angles += angles[:1]
        
        ax = plt.subplot(2, 2, 3, projection='polar')
        ax.plot(angles, mastery_levels, 'o-', linewidth=2, color='blue')
        ax.fill(angles, mastery_levels, alpha=0.25, color='blue')
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(topics)
        ax.set_ylim(0, 1)
        ax.set_title(f'{subject.title()} - Mastery Radar', pad=20)
        ax.grid(True)
    else:
        # Fallback to bar chart for fewer topics
        bars = ax.bar(topics, mastery_levels, color='orange', alpha=0.7)
        ax.set_title('Mastery Level by Topic')
        ax.set_ylabel('Mastery Level')
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    
    # Topic priority scores (if available)
    ax = axes[1, 1]
    priority_scores = [getattr(stats, 'priority_score', 0) for stats in stats_list]
    
    if any(score > 0 for score in priority_scores):
        bars = ax.bar(topics, priority_scores, color='coral', alpha=0.7)
        ax.set_title('Topic Priority Scores')
        ax.set_ylabel('Priority Score')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    else:
        # Show consecutive correct/incorrect instead
        consecutive_correct = [stats.consecutive_correct for stats in stats_list]
        consecutive_incorrect = [stats.consecutive_incorrect for stats in stats_list]
        
        x = np.arange(len(topics))
        width = 0.35
        
        ax.bar(x - width/2, consecutive_correct, width, label='Consecutive Correct', 
               color='green', alpha=0.7)
        ax.bar(x + width/2, consecutive_incorrect, width, label='Consecutive Incorrect', 
               color='red', alpha=0.7)
        
        ax.set_title('Current Streaks by Topic')
        ax.set_ylabel('Consecutive Count')
        ax.set_xticks(x)
        ax.set_xticklabels(topics, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_subject_learning_rooms(analyzer, student, learning_rooms, subject: str, figsize=(12, 6)):
    """Plot learning room performance for a specific subject."""
    # Get rooms for this subject and student
    subject_rooms = [room for room in learning_rooms.values() 
                    if room.subject == subject and room.student_id == student.id]
    
    if not subject_rooms:
        print(f"❌ No learning rooms found for {subject}")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(f'{subject.title()} - Learning Rooms Performance - {student.id}', fontsize=16)
    
    room_names = [room.name for room in subject_rooms]
    
    # Room accuracy comparison
    ax = axes[0]
    accuracies = [room.accuracy_rate for room in subject_rooms]
    questions_attempted = [room.questions_attempted for room in subject_rooms]
    
    bars = ax.bar(room_names, accuracies, color=plt.cm.RdYlGn(accuracies))
    ax.set_title('Room Accuracy Rates')
    ax.set_ylabel('Accuracy Rate')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # Add question count labels on bars
    for bar, acc, count in zip(bars, accuracies, questions_attempted):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
               f'{acc:.2f}\n({count} Q)', ha='center', va='bottom', fontsize=9)
    
    # Room activity timeline
    ax = axes[1]
    for i, room in enumerate(subject_rooms):
        # Calculate time since creation
        time_active = (datetime.now(timezone.utc) - room.session_start).total_seconds() / 3600  # hours
        time_since_activity = (datetime.now(timezone.utc) - room.last_activity).total_seconds() / 3600  # hours
        
        # Plot as horizontal bars
        ax.barh(i, time_active, color='lightblue', alpha=0.7, label='Total Time' if i == 0 else "")
        ax.barh(i, time_active - time_since_activity, color='darkblue', alpha=0.9, 
               label='Active Time' if i == 0 else "")
    
    ax.set_yticks(range(len(subject_rooms)))
    ax.set_yticklabels(room_names)
    ax.set_xlabel('Hours')
    ax.set_title('Room Activity Timeline')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_subject_progress_dashboard(analyzer, student, subject: str, figsize=(16, 12)):
    """Create a comprehensive dashboard for subject progress."""
    
    subject_attempts = [r for r in student.performance_history if r.subject == subject]
    
    if not subject_attempts:
        print(f"❌ No attempts found for {subject}")
        return
    
    # Create comprehensive dashboard
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    fig.suptitle(f'{subject.title()} - Learning Dashboard - {student.id}', fontsize=18, fontweight='bold')
    
    # 1. Overall progress (large plot)
    ax1 = fig.add_subplot(gs[0, :2])
    dates = [attempt.timestamp for attempt in subject_attempts]
    accuracies = [1 if attempt.correct else 0 for attempt in subject_attempts]
    
    # Plot individual attempts
    ax1.scatter(dates, accuracies, alpha=0.5, s=30, c=['green' if acc else 'red' for acc in accuracies])
    
    # Add rolling average
    if len(accuracies) > 5:
        window_size = max(5, len(accuracies) // 10)
        rolling_avg = pd.Series(accuracies).rolling(window=window_size, min_periods=1).mean()
        ax1.plot(dates, rolling_avg, color='blue', linewidth=2, label=f'Rolling Average (n={window_size})')
    
    ax1.set_title('Learning Progress Over Time', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Performance')
    ax1.set_ylim(-0.1, 1.1)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. Current stats summary
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    summary = analyzer.get_subject_performance_summary(student.id, subject)
    stats_text = f"""
    📊 CURRENT STATS
    
    Overall Accuracy: {summary['overall_accuracy']:.1%}
    Current Ability: {summary['current_ability']:.2f}
    Mastery Level: {summary['mastery_level']:.2f}
    
    🔥 Current Streak: {summary['current_streak']}
    🏆 Best Streak: {summary['best_streak']}
    
    📝 Total Questions: {summary['total_attempts']}
    ⏱️ Avg Time/Q: {summary['avg_time_per_question']:.0f}s
    """
    
    ax2.text(0.1, 0.9, stats_text, transform=ax2.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
    
    # 3. Topic performance
    ax3 = fig.add_subplot(gs[1, :])
    subject_topic_stats = {key: stats for key, stats in student.topic_stats.items() 
                          if key[0] == subject}
    
    if subject_topic_stats:
        topics = [key[1] for key in subject_topic_stats.keys()]
        accuracies = [stats.accuracy_rate for stats in subject_topic_stats.values()]
        attempts = [stats.total_attempts for stats in subject_topic_stats.values()]
        
        # Create bubble chart
        scatter = ax3.scatter(range(len(topics)), accuracies, s=[att*20 for att in attempts], 
                             c=accuracies, cmap='RdYlGn', alpha=0.7, edgecolors='black')
        
        ax3.set_xticks(range(len(topics)))
        ax3.set_xticklabels(topics, rotation=45, ha='right')
        ax3.set_ylabel('Accuracy Rate')
        ax3.set_ylim(0, 1)
        ax3.set_title('Topic Performance (Bubble size = # attempts)', fontsize=14)
        ax3.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.set_label('Accuracy Rate')
    
    # 4. Difficulty progression
    ax4 = fig.add_subplot(gs[2, 0])
    difficulties = [attempt.difficulty for attempt in subject_attempts]
    correct_difficulties = [attempt.difficulty for attempt in subject_attempts if attempt.correct]
    incorrect_difficulties = [attempt.difficulty for attempt in subject_attempts if not attempt.correct]
    
    ax4.hist([correct_difficulties, incorrect_difficulties], bins=10, alpha=0.7, 
             label=['Correct', 'Incorrect'], color=['green', 'red'])
    ax4.set_title('Difficulty Distribution')
    ax4.set_xlabel('Question Difficulty')
    ax4.set_ylabel('Frequency')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Time performance
    ax5 = fig.add_subplot(gs[2, 1])
    times = [attempt.time_taken for attempt in subject_attempts]
    correctness = [attempt.correct for attempt in subject_attempts]
    
    correct_times = [t for t, c in zip(times, correctness) if c]
    incorrect_times = [t for t, c in zip(times, correctness) if not c]
    
    ax5.boxplot([correct_times, incorrect_times], labels=['Correct', 'Incorrect'])
    ax5.set_title('Time Distribution')
    ax5.set_ylabel('Time (seconds)')
    ax5.grid(True, alpha=0.3)
    
    # 6. Recommendations
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.axis('off')
    
    recommendations = analyzer.get_learning_recommendations(student.id, subject)
    rec_text = "🎯 RECOMMENDATIONS\n\n" + "\n".join([f"• {rec}" for rec in recommendations[:4]])
    
    ax6.text(0.05, 0.95, rec_text, transform=ax6.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
    
    plt.show()

# ------------------------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------------------------

def save_subject_plots(analyzer, student, subject: str, output_dir: str = "plots"):
    """Save all subject plots to files."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Set matplotlib to non-interactive backend
    plt.ioff()
    
    try:
        # Save bandit posteriors
        plot_subject_bandit_posteriors(analyzer, student, subject)
        plt.savefig(f"{output_dir}/{student.id}_{subject}_bandits.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save learning performance
        plot_subject_learning_performance(analyzer, student, subject)
        plt.savefig(f"{output_dir}/{student.id}_{subject}_performance.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save topic breakdown
        plot_subject_topic_breakdown(analyzer, student, subject)
        plt.savefig(f"{output_dir}/{student.id}_{subject}_topics.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save dashboard
        plot_subject_progress_dashboard(analyzer, student, subject)
        plt.savefig(f"{output_dir}/{student.id}_{subject}_dashboard.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ All plots saved to {output_dir}/")
        
    except Exception as e:
        print(f"❌ Error saving plots: {e}")
    finally:
        plt.ion()  # Turn interactive mode back 
        



def print_performance_summary(summary: Dict, subject: str):
    """Print formatted performance summary for a specific subject"""
    print(f"\n📊 Performance Summary - {subject.title()}")
    print("=" * 60)
    
    if not summary or summary.get('total_attempts', 0) == 0:
        print("📝 No performance data available yet.")
        print("   Start answering questions to see your progress!")
        return
    
    # Overall Performance Section
    print(f"🎯 OVERALL PERFORMANCE")
    print(f"   Total Questions Attempted: {summary['total_attempts']}")
    print(f"   Overall Accuracy: {summary['overall_accuracy']:.1%}")
    print(f"   Current Ability Level: {summary['current_ability']:.2f}/1.0")
    print(f"   Mastery Level: {summary['mastery_level']:.2f}/1.0")
    
    # Streaks Section
    print(f"\n🔥 STREAKS & CONSISTENCY")
    print(f"   Current Streak: {summary['current_streak']} questions")
    print(f"   Best Streak: {summary['best_streak']} questions")
    
    # Performance indicators
    if summary['current_streak'] >= 5:
        print("   🌟 Great momentum! Keep it up!")
    elif summary['current_streak'] >= 3:
        print("   ⚡ Good streak going!")
    elif summary['current_streak'] == 0:
        print("   💪 Ready for a comeback!")
    
    # Time Analysis Section
    print(f"\n⏱️ TIME ANALYSIS")
    print(f"   Total Time Spent: {summary['total_time']//60:.0f} minutes {summary['total_time']%60:.0f} seconds")
    print(f"   Average Time per Question: {summary['avg_time_per_question']:.0f} seconds")
    
    # Time performance feedback
    avg_time = summary['avg_time_per_question']
    if avg_time <= 60:
        print("   🚀 Excellent speed!")
    elif avg_time <= 90:
        print("   ⚡ Good pace!")
    elif avg_time <= 120:
        print("   📈 Room for speed improvement")
    else:
        print("   🐌 Focus on improving speed")
    
    # Topic Breakdown Section
    topic_breakdown = summary.get('topic_breakdown', {})
    if topic_breakdown:
        print(f"\n📚 TOPIC BREAKDOWN")
        print("   " + "-" * 50)
        
        # Sort topics by mastery level (ascending) to show areas needing attention first
        sorted_topics = sorted(topic_breakdown.items(), 
                             key=lambda x: (x[1]['mastery_level'], x[1]['accuracy']))
        
        for topic, stats in sorted_topics:
            accuracy = stats['accuracy']
            attempts = stats['attempts']
            mastery = stats['mastery_level']
            avg_time = stats.get('avg_time', 0)
            
            # Performance indicators
            if accuracy >= 0.8:
                status_icon = "🌟"
                status = "Excellent"
            elif accuracy >= 0.6:
                status_icon = "✅"
                status = "Good"
            elif accuracy >= 0.4:
                status_icon = "📈"
                status = "Improving"
            else:
                status_icon = "🎯"
                status = "Needs Focus"
            
            print(f"   {status_icon} {topic.title():<20} | "
                  f"Accuracy: {accuracy:.1%} | "
                  f"Mastery: {mastery:.2f} | "
                  f"Questions: {attempts}")
            
            if attempts >= 3:  # Only show detailed stats if enough attempts
                print(f"      └─ Status: {status} | Avg Time: {avg_time:.0f}s")
        
        # Topic recommendations
        weak_topics = [topic for topic, stats in topic_breakdown.items() 
                      if stats['accuracy'] < 0.6 and stats['attempts'] >= 3]
        strong_topics = [topic for topic, stats in topic_breakdown.items() 
                        if stats['accuracy'] >= 0.8 and stats['attempts'] >= 3]
        
        print(f"\n   📋 Topic Summary:")
        if strong_topics:
            print(f"      🌟 Strong Areas: {', '.join(strong_topics[:3])}")
        if weak_topics:
            print(f"      🎯 Focus Areas: {', '.join(weak_topics[:3])}")
        
        # Mastery distribution
        mastery_levels = [stats['mastery_level'] for stats in topic_breakdown.values()]
        if mastery_levels:
            avg_mastery = sum(mastery_levels) / len(mastery_levels)
            print(f"      📊 Average Topic Mastery: {avg_mastery:.2f}/1.0")
    
    # Learning Rooms Section
    active_rooms = summary.get('active_rooms', 0)
    if active_rooms > 0:
        print(f"\n🏠 LEARNING ROOMS")
        print(f"   Active Rooms: {active_rooms}")
        print("   💡 Great! Using focused learning rooms helps improve performance")
    
    # Performance Level Assessment
    print(f"\n🎓 PERFORMANCE ASSESSMENT")
    overall_accuracy = summary['overall_accuracy']
    mastery_level = summary['mastery_level']
    current_ability = summary['current_ability']
    
    # Calculate overall grade
    overall_score = (overall_accuracy * 0.4 + mastery_level * 0.4 + current_ability * 0.2)
    
    if overall_score >= 0.9:
        grade = "A+"
        assessment = "Outstanding! You've mastered this subject!"
        emoji = "🏆"
    elif overall_score >= 0.8:
        grade = "A"
        assessment = "Excellent performance! Keep up the great work!"
        emoji = "🌟"
    elif overall_score >= 0.7:
        grade = "B+"
        assessment = "Very good! You're doing well in this subject."
        emoji = "✅"
    elif overall_score >= 0.6:
        grade = "B"
        assessment = "Good progress! Some areas need more practice."
        emoji = "📈"
    elif overall_score >= 0.5:
        grade = "C+"
        assessment = "Making progress! Focus on consistent practice."
        emoji = "💪"
    elif overall_score >= 0.4:
        grade = "C"
        assessment = "Building foundation. Keep practicing regularly!"
        emoji = "📚"
    else:
        grade = "C-"
        assessment = "Early stage. Focus on fundamentals and practice!"
        emoji = "🎯"
    
    print(f"   {emoji} Current Grade: {grade}")
    print(f"   📝 Assessment: {assessment}")
    print(f"   📊 Overall Score: {overall_score:.2f}/1.0")
    
    # Progress indicators and motivation
    print(f"\n🚀 NEXT STEPS")
    if overall_accuracy < 0.5:
        print("   1. Focus on understanding basic concepts")
        print("   2. Practice easier questions to build confidence")
        print("   3. Take time to review incorrect answers")
    elif overall_accuracy < 0.7:
        print("   1. Identify and focus on weak topics")
        print("   2. Try medium difficulty questions")
        print("   3. Work on consistent practice schedule")
    elif overall_accuracy < 0.85:
        print("   1. Challenge yourself with harder questions")
        print("   2. Focus on speed improvement")
        print("   3. Explore advanced topics")
    else:
        print("   1. Maintain excellence with regular practice")
        print("   2. Help others or teach concepts")
        print("   3. Explore related advanced subjects")
    
    # Motivational closing
    total_attempts = summary['total_attempts']
    if total_attempts < 10:
        print(f"\n🌱 You're just getting started! Complete more questions to see detailed insights.")
    elif total_attempts < 50:
        print(f"\n📈 Good momentum! Keep practicing to build mastery.")
    elif total_attempts < 100:
        print(f"\n🔥 Solid progress! You're building real expertise.")
    else:
        print(f"\n🏆 Impressive dedication! {total_attempts} questions completed!")
    
    print("=" * 60)
    
    # Wait for user to read
    input("\nPress Enter to continue...")