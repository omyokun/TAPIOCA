#!/usr/bin/env python3
"""
MATH500 Evaluation Script
Evaluates baseline and fine-tuned models with robust \boxed{} answer extraction

Usage:
    python evaluate_math500.py \
        --baseline_model meta-llama/Llama-3.1-8B-Instruct \
        --finetuned_model ./math_finetuned_model \
        --num_samples 50
"""

import os
import re
import json
import argparse
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass
from datetime import datetime

import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


# ============================================================================ #
#                         ANSWER EXTRACTION (ROBUST)
# ============================================================================ #

class MathAnswerExtractor:
    """
    Robust answer extractor for MATH problems.
    Handles various \boxed{} formats and normalizes answers for comparison.
    """
    
    @staticmethod
    def extract_boxed_answer(text: str) -> Optional[str]:
        """
        Extract answer from \boxed{} format.
        Handles nested braces and various edge cases.
        """
        if not text:
            return None
        
        # Method 1: Find \boxed{...} with proper brace matching
        boxed_pattern = r'\\boxed\s*\{'
        matches = list(re.finditer(boxed_pattern, text))
        
        if matches:
            # Take the LAST \boxed{} (usually the final answer)
            last_match = matches[-1]
            start_idx = last_match.end()
            
            # Find matching closing brace
            brace_count = 1
            idx = start_idx
            while idx < len(text) and brace_count > 0:
                if text[idx] == '{':
                    brace_count += 1
                elif text[idx] == '}':
                    brace_count -= 1
                idx += 1
            
            if brace_count == 0:
                answer = text[start_idx:idx-1]
                return answer.strip()
        
        # Method 2: Try simpler regex patterns
        simple_patterns = [
            r'\\boxed\{([^{}]+)\}',  # Simple non-nested
            r'\\boxed\s*\{([^{}]+)\}',  # With optional space
            r'boxed\{([^{}]+)\}',  # Without backslash
        ]
        
        for pattern in simple_patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[-1].strip()
        
        return None
    
    @staticmethod
    def extract_final_answer(text: str) -> Optional[str]:
        """
        Extract answer using multiple strategies.
        Falls back to #### format if \boxed{} not found.
        """
        # Try \boxed{} first
        answer = MathAnswerExtractor.extract_boxed_answer(text)
        if answer:
            return answer
        
        # Try #### format (GSM8K style)
        hash_pattern = r'####\s*(.+?)(?:\n|$)'
        matches = re.findall(hash_pattern, text)
        if matches:
            return matches[-1].strip()
        
        # Try "The answer is" pattern
        answer_patterns = [
            r'[Tt]he\s+(?:final\s+)?answer\s+is[:\s]+(.+?)(?:\.|$)',
            r'[Aa]nswer[:\s]+(.+?)(?:\.|$)',
            r'=\s*(.+?)$',  # Last equation result
        ]
        
        for pattern in answer_patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[-1].strip()
        
        return None
    
    @staticmethod
    def normalize_answer(answer: str) -> str:
        """
        Normalize answer for comparison.
        Handles LaTeX, fractions, and various formats.
        """
        if not answer:
            return ""
        
        answer = answer.strip()
        
        # Remove common LaTeX wrappers
        answer = re.sub(r'^\$+|\$+$', '', answer)  # Remove $ signs
        answer = re.sub(r'^\\left|\\right$', '', answer)
        
        # Normalize whitespace
        answer = ' '.join(answer.split())
        
        # Normalize common LaTeX commands
        replacements = [
            (r'\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'(\1)/(\2)'),
            (r'\\dfrac\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'(\1)/(\2)'),
            (r'\\tfrac\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'(\1)/(\2)'),
            (r'\\sqrt\s*\{([^{}]+)\}', r'sqrt(\1)'),
            (r'\\pi', 'pi'),
            (r'\\infty', 'inf'),
            (r'\\cdot', '*'),
            (r'\\times', '*'),
            (r'\\div', '/'),
            (r'\\pm', '±'),
            (r'\\text\s*\{([^{}]+)\}', r'\1'),
            (r'\\textbf\s*\{([^{}]+)\}', r'\1'),
            (r'\\mathrm\s*\{([^{}]+)\}', r'\1'),
            (r'\\mathbf\s*\{([^{}]+)\}', r'\1'),
            (r'\\left\s*[\(\[\{]', '('),
            (r'\\right\s*[\)\]\}]', ')'),
            (r'\\,', ' '),
            (r'\\;', ' '),
            (r'\\!', ''),
            (r'\\quad', ' '),
            (r'\\qquad', ' '),
        ]
        
        for pattern, replacement in replacements:
            answer = re.sub(pattern, replacement, answer)
        
        # Remove remaining backslashes before letters (LaTeX commands)
        answer = re.sub(r'\\([a-zA-Z]+)', r'\1', answer)
        
        # Normalize spaces around operators
        answer = re.sub(r'\s*([+\-*/=<>])\s*', r' \1 ', answer)
        answer = ' '.join(answer.split())
        
        # Convert to lowercase for comparison
        answer = answer.lower()
        
        return answer
    
    @staticmethod
    def compare_answers(predicted: str, ground_truth: str) -> bool:
        """
        Compare predicted and ground truth answers with normalization.
        """
        if not predicted or not ground_truth:
            return False
        
        # Normalize both answers
        pred_norm = MathAnswerExtractor.normalize_answer(predicted)
        gt_norm = MathAnswerExtractor.normalize_answer(ground_truth)
        
        # Direct comparison
        if pred_norm == gt_norm:
            return True
        
        # Try numeric comparison
        try:
            pred_num = MathAnswerExtractor._parse_number(pred_norm)
            gt_num = MathAnswerExtractor._parse_number(gt_norm)
            if pred_num is not None and gt_num is not None:
                return abs(pred_num - gt_num) < 1e-6
        except:
            pass
        
        # Try without spaces
        if pred_norm.replace(' ', '') == gt_norm.replace(' ', ''):
            return True
        
        # Try removing parentheses
        pred_no_paren = re.sub(r'[()]', '', pred_norm)
        gt_no_paren = re.sub(r'[()]', '', gt_norm)
        if pred_no_paren == gt_no_paren:
            return True
        
        return False
    
    @staticmethod
    def _parse_number(s: str) -> Optional[float]:
        """Try to parse a string as a number."""
        s = s.strip()
        
        # Remove common prefixes/suffixes
        s = re.sub(r'^[=:\s]+|[=:\s]+$', '', s)
        
        # Handle fractions
        frac_match = re.match(r'^\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?$', s.replace(' ', ''))
        if frac_match:
            num, denom = float(frac_match.group(1)), float(frac_match.group(2))
            if denom != 0:
                return num / denom
        
        # Handle percentages
        if s.endswith('%'):
            try:
                return float(s[:-1]) / 100
            except:
                pass
        
        # Direct parse
        try:
            return float(s)
        except:
            pass
        
        return None


# ============================================================================ #
#                              MODEL EVALUATION
# ============================================================================ #

@dataclass
class EvaluationResult:
    """Store evaluation results for a single example."""
    idx: int
    problem: str
    ground_truth: str
    ground_truth_extracted: str
    prediction: str
    prediction_extracted: str
    is_correct: bool
    generation_time: float


class MathEvaluator:
    """Evaluator for MATH500 problems."""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
    ):
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        
        print(f"\nLoading model from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        # Setup padding
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        print(f"Model loaded successfully!")
    
    def create_prompt(self, problem: str) -> str:
        """Create prompt for the model."""
        system_prompt = (
            "You are a mathematical problem-solving assistant. "
            "Solve the given math problem step by step with clear reasoning. "
            "Show all your work and calculations. "
            "At the end, provide your final answer in \\boxed{} format."
        )
        
        user_content = f"Problem: {problem}\n\nSolve this step-by-step and put your final answer in \\boxed{{}}."
        
        # Try to use native chat template
        if hasattr(self.tokenizer, 'apply_chat_template') and self.tokenizer.chat_template:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ]
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                return prompt
            except:
                pass
        
        # Fallback to simple format
        return f"System: {system_prompt}\n\nUser: {user_content}\n\nAssistant:"
    
    def generate(self, problem: str) -> Tuple[str, float]:
        """Generate solution for a problem."""
        import time
        
        prompt = self.create_prompt(problem)
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # Greedy decoding for reproducibility
                temperature=None if self.temperature == 0 else self.temperature,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        generation_time = time.time() - start_time
        
        # Decode only the new tokens
        input_length = inputs['input_ids'].shape[1]
        generated_tokens = outputs[0][input_length:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        return response, generation_time
    
    def evaluate_single(self, idx: int, problem: str, ground_truth_solution: str) -> EvaluationResult:
        """Evaluate a single problem."""
        # Extract ground truth answer
        gt_extracted = MathAnswerExtractor.extract_final_answer(ground_truth_solution)
        
        # Generate prediction
        prediction, gen_time = self.generate(problem)
        
        # Extract predicted answer
        pred_extracted = MathAnswerExtractor.extract_final_answer(prediction)
        
        # Compare answers
        is_correct = MathAnswerExtractor.compare_answers(pred_extracted, gt_extracted)
        
        return EvaluationResult(
            idx=idx,
            problem=problem,
            ground_truth=ground_truth_solution,
            ground_truth_extracted=gt_extracted or "",
            prediction=prediction,
            prediction_extracted=pred_extracted or "",
            is_correct=is_correct,
            generation_time=gen_time,
        )


# ============================================================================ #
#                              MAIN EVALUATION
# ============================================================================ #

def load_math500(num_samples: int = 50, seed: int = 42) -> List[Dict]:
    """Load MATH500 dataset from local CSV."""
    print(f"\nLoading MATH500 dataset...")

    csv_path = os.environ.get('TAPIOCA_MATH500_CSV', './data/MATH-500.csv')
    df = pd.read_csv(csv_path)
    data = [{"problem": row["problem"], "solution": row["solution"]} for _, row in df.iterrows()]
    print(f"Loaded {len(data)} samples from CSV")

    # Take first N samples or random sample
    if num_samples < len(data):
        import random
        random.seed(seed)
        data = random.sample(data, num_samples)

    print(f"Using {len(data)} samples")
    return data

def run_evaluation(
    model_path: str,
    data: List[Dict],
    model_name: str = "Model",
    device: str = "cuda",
) -> Tuple[List[EvaluationResult], float]:
    """Run evaluation on a model."""
    
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"Model path: {model_path}")
    print(f"{'='*60}")
    
    evaluator = MathEvaluator(model_path, device=device)
    
    results = []
    correct = 0
    
    for idx, item in enumerate(tqdm(data, desc=f"Evaluating {model_name}")):
        result = evaluator.evaluate_single(
            idx=idx,
            problem=item["problem"],
            ground_truth_solution=item["solution"],
        )
        results.append(result)
        
        if result.is_correct:
            correct += 1
        
        # Print progress every 10 samples
        if (idx + 1) % 10 == 0:
            current_acc = correct / (idx + 1)
            print(f"  Progress: {idx+1}/{len(data)} | Current Accuracy: {current_acc:.2%}")
    
    accuracy = correct / len(data) if data else 0
    
    # Clean up
    del evaluator
    torch.cuda.empty_cache()
    
    return results, accuracy


def print_comparison_report(
    baseline_results: List[EvaluationResult],
    baseline_acc: float,
    finetuned_results: List[EvaluationResult],
    finetuned_acc: float,
):
    """Print detailed comparison report."""
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS COMPARISON")
    print("="*80)
    
    print(f"\n{'Metric':<30} {'Baseline':<20} {'Fine-tuned':<20}")
    print("-"*70)
    print(f"{'Accuracy':<30} {baseline_acc:<20.2%} {finetuned_acc:<20.2%}")
    print(f"{'Correct':<30} {sum(r.is_correct for r in baseline_results):<20} {sum(r.is_correct for r in finetuned_results):<20}")
    print(f"{'Total':<30} {len(baseline_results):<20} {len(finetuned_results):<20}")
    
    # Calculate improvement
    improvement = finetuned_acc - baseline_acc
    print(f"\n{'Improvement':<30} {improvement:+.2%}")
    
    # Avg generation time
    baseline_time = sum(r.generation_time for r in baseline_results) / len(baseline_results)
    finetuned_time = sum(r.generation_time for r in finetuned_results) / len(finetuned_results)
    print(f"{'Avg Generation Time':<30} {baseline_time:<20.2f}s {finetuned_time:<20.2f}s")
    
    # Show examples where fine-tuned improved
    print("\n" + "-"*80)
    print("Examples where fine-tuned model IMPROVED:")
    print("-"*80)
    
    improved_count = 0
    for b_res, f_res in zip(baseline_results, finetuned_results):
        if f_res.is_correct and not b_res.is_correct:
            improved_count += 1
            if improved_count <= 3:  # Show first 3
                print(f"\nExample {b_res.idx + 1}:")
                print(f"  Problem: {b_res.problem[:100]}...")
                print(f"  Ground Truth: {b_res.ground_truth_extracted}")
                print(f"  Baseline predicted: {b_res.prediction_extracted} ❌")
                print(f"  Fine-tuned predicted: {f_res.prediction_extracted} ✓")
    
    print(f"\nTotal improved: {improved_count}")
    
    # Show examples where fine-tuned regressed
    print("\n" + "-"*80)
    print("Examples where fine-tuned model REGRESSED:")
    print("-"*80)
    
    regressed_count = 0
    for b_res, f_res in zip(baseline_results, finetuned_results):
        if b_res.is_correct and not f_res.is_correct:
            regressed_count += 1
            if regressed_count <= 3:  # Show first 3
                print(f"\nExample {b_res.idx + 1}:")
                print(f"  Problem: {b_res.problem[:100]}...")
                print(f"  Ground Truth: {b_res.ground_truth_extracted}")
                print(f"  Baseline predicted: {b_res.prediction_extracted} ✓")
                print(f"  Fine-tuned predicted: {f_res.prediction_extracted} ❌")
    
    print(f"\nTotal regressed: {regressed_count}")
    
    print("\n" + "="*80)


def save_results(
    baseline_results: List[EvaluationResult],
    baseline_acc: float,
    finetuned_results: List[EvaluationResult],
    finetuned_acc: float,
    output_path: str,
):
    """Save results to JSON file."""
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "baseline_accuracy": baseline_acc,
            "finetuned_accuracy": finetuned_acc,
            "improvement": finetuned_acc - baseline_acc,
            "num_samples": len(baseline_results),
        },
        "baseline_results": [
            {
                "idx": r.idx,
                "problem": r.problem[:200],
                "ground_truth_extracted": r.ground_truth_extracted,
                "prediction_extracted": r.prediction_extracted,
                "is_correct": r.is_correct,
                "generation_time": r.generation_time,
            }
            for r in baseline_results
        ],
        "finetuned_results": [
            {
                "idx": r.idx,
                "problem": r.problem[:200],
                "ground_truth_extracted": r.ground_truth_extracted,
                "prediction_extracted": r.prediction_extracted,
                "is_correct": r.is_correct,
                "generation_time": r.generation_time,
            }
            for r in finetuned_results
        ],
    }
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate models on MATH500")
    
    parser.add_argument(
        "--baseline_model",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Path or name of baseline model"
    )
    parser.add_argument(
        "--finetuned_model",
        type=str,
        required=True,
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=50,
        help="Number of samples to evaluate"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./evaluation_results.json",
        help="Path to save results"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use"
    )
    parser.add_argument(
        "--baseline_only",
        action="store_true",
        help="Only evaluate baseline model"
    )
    parser.add_argument(
        "--finetuned_only",
        action="store_true",
        help="Only evaluate fine-tuned model"
    )
    
    args = parser.parse_args()
    
    # Load data
    data = load_math500(args.num_samples, args.seed)
    
    baseline_results, baseline_acc = None, 0
    finetuned_results, finetuned_acc = None, 0
    
    # Evaluate baseline
    if not args.finetuned_only:
        baseline_results, baseline_acc = run_evaluation(
            args.baseline_model,
            data,
            model_name="Baseline",
            device=args.device,
        )
        print(f"\nBaseline Accuracy: {baseline_acc:.2%}")
    
    # Evaluate fine-tuned
    if not args.baseline_only:
        finetuned_results, finetuned_acc = run_evaluation(
            args.finetuned_model,
            data,
            model_name="Fine-tuned",
            device=args.device,
        )
        print(f"\nFine-tuned Accuracy: {finetuned_acc:.2%}")
    
    # Print comparison
    if baseline_results and finetuned_results:
        print_comparison_report(
            baseline_results, baseline_acc,
            finetuned_results, finetuned_acc,
        )
        
        # Save results
        save_results(
            baseline_results, baseline_acc,
            finetuned_results, finetuned_acc,
            args.output_path,
        )
    elif baseline_results:
        print(f"\n{'='*60}")
        print(f"Baseline Accuracy: {baseline_acc:.2%} ({sum(r.is_correct for r in baseline_results)}/{len(baseline_results)})")
        print(f"{'='*60}")
    elif finetuned_results:
        print(f"\n{'='*60}")
        print(f"Fine-tuned Accuracy: {finetuned_acc:.2%} ({sum(r.is_correct for r in finetuned_results)}/{len(finetuned_results)})")
        print(f"{'='*60}")
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()