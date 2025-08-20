import json
import os
import re
import math
from typing import Dict, List, Any, Optional, Tuple, Set
from collections import Counter


class SATMathTopicMapper:
    """Maps questions to proper SAT Math topics and subtopics using keyword matching and similarity scoring."""
    
    def __init__(self):
        self.topic_keywords = {
            "Algebra": {
                "Linear Equations and Inequalities": [
                    "linear equation", "linear inequality", "slope", "y-intercept", 
                    "solve for x", "solve for y", "ax + b", "mx + b", "2x +", "3x -", 
                    "= 17", "= 0", "inequality", "greater than", "less than", "equation",
                    "variable", "coefficient", "constant", "solution", "isolate"
                ],
                "Systems of Equations": [
                    "system of equations", "system of inequalities", "two equations",
                    "substitution", "elimination", "intersection", "simultaneous",
                    "multiple equations", "pair of equations", "solve system"
                ],
                "Quadratic Equations": [
                    "quadratic", "x²", "x^2", "parabola", "vertex", "ax² + bx + c",
                    "factoring", "quadratic formula", "discriminant", "x2", "squared",
                    "second degree", "polynomial degree 2"
                ],
                "Functions": [
                    "f(x)", "g(x)", "h(x)", "function", "f(", "g(", "h(", 
                    "domain", "range", "evaluate", "substitute", "input", "output",
                    "function notation", "mapping", "relation"
                ],
                "Exponential Functions": [
                    "exponential", "a^x", "growth", "decay", "compound interest",
                    "base", "exponent", "e^x", "exponential growth", "exponential decay"
                ],
                "Rational Expressions": [
                    "fraction", "rational", "denominator", "numerator", 
                    "cross multiply", "proportion", "ratio", "quotient"
                ],
                "Radicals": [
                    "square root", "√", "sqrt", "radical", "cube root", "nth root",
                    "rationalize", "simplify radical", "root", "radicand"
                ]
            },
            "Advanced Math": {
                "Polynomial Operations": [
                    "polynomial", "degree", "coefficient", "binomial", "trinomial",
                    "multiply polynomials", "factor", "FOIL", "expand", "distribute"
                ],
                "Function Properties": [
                    "inverse function", "composition", "even function", "odd function",
                    "transformation", "shift", "reflect", "symmetry", "periodic"
                ],
                "Logarithmic Functions": [
                    "logarithm", "log", "ln", "natural log", "log base",
                    "logarithmic scale", "log10", "common log"
                ],
                "Complex Numbers": [
                    "complex", "imaginary", "i", "real part", "imaginary part",
                    "conjugate", "complex plane", "imaginary unit"
                ]
            },
            "Problem-Solving and Data Analysis": {
                "Ratios and Proportions": [
                    "ratio", "proportion", "rate", "unit rate", "scale factor",
                    "percent", "percentage", "increase", "decrease", "%", "proportional"
                ],
                "Statistics": [
                    "mean", "median", "mode", "average", "standard deviation",
                    "variance", "range", "quartile", "percentile", "data set",
                    "central tendency", "spread", "distribution"
                ],
                "Probability": [
                    "probability", "chance", "likely", "outcome", "sample space",
                    "independent", "dependent", "conditional", "event", "random"
                ],
                "Data Interpretation": [
                    "graph", "chart", "table", "scatter plot", "histogram",
                    "bar graph", "line graph", "trend", "correlation", "data",
                    "interpret", "analyze", "pattern"
                ],
                "Linear Models": [
                    "linear model", "regression", "line of best fit", "correlation",
                    "residual", "r-value", "trend line", "linear relationship"
                ]
            },
            "Geometry and Trigonometry": {
                "Area and Volume": [
                    "area", "volume", "surface area", "perimeter", "circumference",
                    "rectangle", "square", "triangle", "circle", "cylinder", "sphere",
                    "cone", "pyramid", "prism", "measurement"
                ],
                "Triangles": [
                    "triangle", "right triangle", "isosceles", "equilateral",
                    "pythagorean", "hypotenuse", "similarity", "congruent", "angle",
                    "side", "vertex", "acute", "obtuse"
                ],
                "Trigonometry": [
                    "sin", "cos", "tan", "sine", "cosine", "tangent",
                    "trigonometric", "angle", "degree", "radian", "trig",
                    "opposite", "adjacent", "hypotenuse"
                ],
                "Circles": [
                    "circle", "radius", "diameter", "arc", "sector", "chord",
                    "tangent line", "central angle", "inscribed angle", "pi",
                    "circumference", "circular"
                ],
                "Coordinate Geometry": [
                    "coordinate", "x-axis", "y-axis", "origin", "quadrant",
                    "distance formula", "midpoint", "slope formula", "point",
                    "passing through", "line", "plane", "coordinate system"
                ]
            }
        }
        
        # Create topic descriptions for similarity matching
        self.topic_descriptions = self._create_topic_descriptions()
    
    def _create_topic_descriptions(self) -> Dict[str, str]:
        """Create comprehensive descriptions for each topic/subtopic combination."""
        descriptions = {}
        
        for topic, subtopics in self.topic_keywords.items():
            for subtopic, keywords in subtopics.items():
                # Combine keywords into a description
                desc = f"{topic} {subtopic} " + " ".join(keywords)
                descriptions[f"{topic}::{subtopic}"] = desc.lower()
        
        return descriptions
    
    def _tokenize(self, text: str) -> Set[str]:
        """Tokenize text into words, handling mathematical notation."""
        # Remove LaTeX formatting but keep mathematical content
        text = re.sub(r'\$([^$]+)\$', r'\1', text)  # Remove $ delimiters
        text = re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', text)  # Remove LaTeX commands
        
        # Split on whitespace and punctuation, but keep mathematical symbols
        tokens = re.findall(r'[a-zA-Z]+|\d+|[+\-*/=<>²³√π]|\([^)]*\)', text.lower())
        
        # Add some mathematical pattern recognition
        if re.search(r'f\([^)]*\)', text):
            tokens.append('function')
        if re.search(r'x²|x\^2', text):
            tokens.append('quadratic')
        if re.search(r'\(\s*\d+\s*,\s*\d+\s*\)', text):
            tokens.append('coordinate')
            
        return set(tokens)
    
    def _calculate_jaccard_similarity(self, set1: Set[str], set2: Set[str]) -> float:
        """Calculate Jaccard similarity between two sets."""
        if not set1 and not set2:
            return 0.0
        
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_cosine_similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts."""
        tokens1 = self._tokenize(text1)
        tokens2 = self._tokenize(text2)
        
        # Create word frequency vectors
        all_tokens = tokens1.union(tokens2)
        if not all_tokens:
            return 0.0
        
        # Count frequencies in both texts
        freq1 = Counter(re.findall(r'[a-zA-Z]+|\d+|[+\-*/=<>²³√π]', text1.lower()))
        freq2 = Counter(re.findall(r'[a-zA-Z]+|\d+|[+\-*/=<>²³√π]', text2.lower()))
        
        # Calculate dot product and magnitudes
        dot_product = sum(freq1[token] * freq2[token] for token in all_tokens)
        magnitude1 = math.sqrt(sum(freq1[token]**2 for token in all_tokens))
        magnitude2 = math.sqrt(sum(freq2[token]**2 for token in all_tokens))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def _calculate_keyword_score(self, question_text: str, keywords: List[str]) -> float:
        """Calculate keyword-based score with weighted matching."""
        question_lower = question_text.lower()
        score = 0
        
        for keyword in keywords:
            if keyword.lower() in question_lower:
                # Give higher weight to exact mathematical expressions
                if any(char in keyword for char in ['=', '+', '-', '*', '/', '^', '²']):
                    score += 3
                elif len(keyword) > 8:  # Longer, more specific terms
                    score += 2
                else:
                    score += 1
        
        return score / len(keywords) if keywords else 0
    
    def analyze_question_content(self, question_text: str) -> Tuple[str, str, Dict[str, float]]:
        """Analyze question content using multiple similarity measures."""
        
        question_tokens = self._tokenize(question_text)
        scores = {}
        
        # Calculate similarity scores for each topic/subtopic
        for topic_key, description in self.topic_descriptions.items():
            topic, subtopic = topic_key.split("::")
            keywords = self.topic_keywords[topic][subtopic]
            
            # 1. Keyword-based score (weighted)
            keyword_score = self._calculate_keyword_score(question_text, keywords)
            
            # 2. Jaccard similarity
            desc_tokens = self._tokenize(description)
            jaccard_score = self._calculate_jaccard_similarity(question_tokens, desc_tokens)
            
            # 3. Cosine similarity
            cosine_score = self._calculate_cosine_similarity(question_text, description)
            
            # Combine scores with weights
            combined_score = (
                0.5 * keyword_score +      # High weight for exact keyword matches
                0.3 * jaccard_score +      # Medium weight for token overlap
                0.2 * cosine_score         # Lower weight for semantic similarity
            )
            
            scores[topic_key] = combined_score
        
        # Find the best matching topic and subtopic
        if not scores or max(scores.values()) == 0:
            # Fallback to symbol-based inference
            topic, subtopic = self._infer_from_symbols(question_text)
            return topic, subtopic, scores
        
        best_topic_key = max(scores.items(), key=lambda x: x[1])[0]
        best_topic, best_subtopic = best_topic_key.split("::")
        
        return best_topic, best_subtopic, scores
    
    def _infer_from_symbols(self, question_text: str) -> Tuple[str, str]:
        """Infer topic from mathematical symbols when similarity scores are low."""
        # Look for function notation
        if re.search(r'f\(.*\)', question_text):
            return "Algebra", "Functions"
        elif re.search(r'x²|x\^2|\^2|x2.*\-.*x.*\+', question_text):
            return "Algebra", "Quadratic Equations"
        elif re.search(r'√|sqrt', question_text):
            return "Algebra", "Radicals"
        elif re.search(r'sin|cos|tan', question_text, re.IGNORECASE):
            return "Geometry and Trigonometry", "Trigonometry"
        elif re.search(r'%|percent', question_text, re.IGNORECASE):
            return "Problem-Solving and Data Analysis", "Ratios and Proportions"
        elif re.search(r'area|volume|perimeter', question_text, re.IGNORECASE):
            return "Geometry and Trigonometry", "Area and Volume"
        elif re.search(r'\(\s*\d+\s*,\s*\d+\s*\)', question_text):  # Coordinate pairs
            return "Geometry and Trigonometry", "Coordinate Geometry"
        elif re.search(r'\dx\s*[+\-]|\dx\s*=', question_text):  # Linear equations
            return "Algebra", "Linear Equations and Inequalities"
        else:
            return "Algebra", "Linear Equations and Inequalities"  # Default fallback


def remap_question_topics(question: Dict[str, Any], topic_mapper: SATMathTopicMapper) -> Dict[str, Any]:
    """Remap a question's topic and subtopic based on similarity analysis."""
    
    question_text = question.get("question", "")
    
    # Use similarity analysis to determine proper topic/subtopic
    mapped_topic, mapped_subtopic, similarity_scores = topic_mapper.analyze_question_content(question_text)
    
    # Create a new question object with updated topics
    updated_question = question.copy()
    updated_question["original_topic"] = question.get("topic")  # Preserve original
    updated_question["original_subtopic"] = question.get("subtopic")  # Preserve original
    updated_question["topic"] = mapped_topic
    updated_question["subtopic"] = mapped_subtopic
    
    # Add confidence score based on best similarity score
    best_score = max(similarity_scores.values()) if similarity_scores else 0.0
    updated_question["topic_confidence"] = round(best_score, 3)
    
    # Add flag for low confidence assignments (may need manual review)
    updated_question["needs_review"] = best_score < 0.1
    
    return updated_question


def generate_comparison_report(original_questions: List[Dict[str, Any]], 
                             updated_questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a comparison report showing changes made with confidence scores."""
    
    changes = []
    topic_changes = {}
    subtopic_changes = {}
    low_confidence_count = 0
    
    for orig, updated in zip(original_questions, updated_questions):
        confidence = updated.get("topic_confidence", 0.0)
        needs_review = updated.get("needs_review", False)
        
        if needs_review:
            low_confidence_count += 1
        
        if orig.get("topic") != updated.get("topic") or orig.get("subtopic") != updated.get("subtopic"):
            change = {
                "question_id": updated.get("question_id"),
                "question": updated.get("question", "")[:100] + "..." if len(updated.get("question", "")) > 100 else updated.get("question", ""),
                "original_topic": orig.get("topic"),
                "original_subtopic": orig.get("subtopic"),
                "new_topic": updated.get("topic"),
                "new_subtopic": updated.get("subtopic"),
                "confidence": confidence,
                "needs_review": needs_review
            }
            changes.append(change)
            
            # Track topic changes
            old_topic = orig.get("topic", "Unknown")
            new_topic = updated.get("topic", "Unknown")
            if old_topic != new_topic:
                key = f"{old_topic} → {new_topic}"
                topic_changes[key] = topic_changes.get(key, 0) + 1
            
            # Track subtopic changes
            old_subtopic = orig.get("subtopic", "Unknown")
            new_subtopic = updated.get("subtopic", "Unknown")
            if old_subtopic != new_subtopic:
                key = f"{old_subtopic} → {new_subtopic}"
                subtopic_changes[key] = subtopic_changes.get(key, 0) + 1
    
    return {
        "total_questions": len(original_questions),
        "questions_changed": len(changes),
        "change_percentage": (len(changes) / len(original_questions)) * 100 if original_questions else 0,
        "low_confidence_assignments": low_confidence_count,
        "changes": changes,
        "topic_changes": topic_changes,
        "subtopic_changes": subtopic_changes
    }


def generate_final_statistics(questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate statistics about the final dataset including confidence metrics."""
    stats = {
        "total_questions": len(questions),
        "topics": {},
        "difficulty_distribution": {},
        "confidence_stats": {
            "high_confidence": 0,      # > 0.5
            "medium_confidence": 0,    # 0.1 - 0.5
            "low_confidence": 0        # < 0.1
        }
    }
    
    confidence_scores = []
    
    for question in questions:
        # Topic distribution
        topic = question.get("topic", "Unknown")
        subtopic = question.get("subtopic", "Unknown")
        
        if topic not in stats["topics"]:
            stats["topics"][topic] = {"count": 0, "subtopics": {}}
        
        stats["topics"][topic]["count"] += 1
        
        if subtopic not in stats["topics"][topic]["subtopics"]:
            stats["topics"][topic]["subtopics"][subtopic] = 0
        stats["topics"][topic]["subtopics"][subtopic] += 1
        
        # Difficulty distribution
        difficulty = question.get("difficulty", 0.5)
        if difficulty <= 0.3:
            diff_label = "Easy"
        elif difficulty <= 0.6:
            diff_label = "Medium"
        else:
            diff_label = "Hard"
            
        stats["difficulty_distribution"][diff_label] = stats["difficulty_distribution"].get(diff_label, 0) + 1
        
        # Confidence statistics
        confidence = question.get("topic_confidence", 0.0)
        confidence_scores.append(confidence)
        
        if confidence > 0.5:
            stats["confidence_stats"]["high_confidence"] += 1
        elif confidence > 0.1:
            stats["confidence_stats"]["medium_confidence"] += 1
        else:
            stats["confidence_stats"]["low_confidence"] += 1
    
    # Add confidence summary
    if confidence_scores:
        stats["confidence_stats"]["average"] = round(sum(confidence_scores) / len(confidence_scores), 3)
        stats["confidence_stats"]["median"] = round(sorted(confidence_scores)[len(confidence_scores)//2], 3)
    
    return stats


def remap_dataset_topics(input_path: str, output_path: str, 
                        report_path: Optional[str] = None,
                        stats_path: Optional[str] = None) -> str:
    """Remap topics and subtopics using similarity-based analysis."""
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Source file not found: {input_path}")
    
    # Load the existing dataset
    with open(input_path, 'r', encoding='utf-8') as file:
        original_questions = json.load(file)
    
    if not isinstance(original_questions, list):
        raise ValueError("Expected input file to contain a list of questions")
    
    topic_mapper = SATMathTopicMapper()
    updated_questions = []
    
    # Process each question
    print(f"Processing {len(original_questions)} questions...")
    for i, question in enumerate(original_questions):
        try:
            updated_question = remap_question_topics(question, topic_mapper)
            updated_questions.append(updated_question)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} questions...")
                
        except Exception as e:
            print(f"Error processing question {question.get('question_id', 'unknown')}: {str(e)}")
            # Keep original question if processing fails
            updated_questions.append(question)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save updated dataset
    with open(output_path, 'w', encoding='utf-8') as out_file:
        json.dump(updated_questions, out_file, ensure_ascii=False, indent=2)
    
    # Generate comparison report
    if report_path:
        report = generate_comparison_report(original_questions, updated_questions)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as report_file:
            json.dump(report, report_file, ensure_ascii=False, indent=2)
        
        print(f"\nRemapping Report:")
        print(f"Total questions: {report['total_questions']}")
        print(f"Questions changed: {report['questions_changed']} ({report['change_percentage']:.1f}%)")
        print(f"Low confidence assignments: {report['low_confidence_assignments']}")
        
        if report['topic_changes']:
            print(f"\nMost common topic changes:")
            for change, count in sorted(report['topic_changes'].items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"  {change}: {count} questions")
    
    # Generate final statistics
    if stats_path:
        stats = generate_final_statistics(updated_questions)
        os.makedirs(os.path.dirname(stats_path), exist_ok=True)
        with open(stats_path, 'w', encoding='utf-8') as stats_file:
            json.dump(stats, stats_file, ensure_ascii=False, indent=2)
        
        print(f"\nFinal Dataset Statistics:")
        print(f"Total questions: {stats['total_questions']}")
        print(f"Confidence Distribution:")
        print(f"  High confidence (>0.5): {stats['confidence_stats']['high_confidence']}")
        print(f"  Medium confidence (0.1-0.5): {stats['confidence_stats']['medium_confidence']}")
        print(f"  Low confidence (<0.1): {stats['confidence_stats']['low_confidence']}")
        print(f"  Average confidence: {stats['confidence_stats'].get('average', 0.0)}")
        
        print(f"\nTopic distribution:")
        for topic, data in stats["topics"].items():
            print(f"  {topic}: {data['count']} questions")
            for subtopic, count in data["subtopics"].items():
                print(f"    - {subtopic}: {count}")
    
    return output_path


if __name__ == "__main__":
    # Example usage
    input_file = "datasets/math.json"
    output_file = "datasets/remapped_math.json"
    report_file = "datasets/remapping_report.json"
    stats_file = "datasets/final_stats.json"
    
    try:
        result_path = remap_dataset_topics(input_file, output_file, report_file, stats_file)
        print(f"\nDataset remapped and saved to {result_path}")
        print(f"Remapping report saved to {report_file}")
        print(f"Final statistics saved to {stats_file}")
    except Exception as e:
        print(f"Error: {str(e)}")