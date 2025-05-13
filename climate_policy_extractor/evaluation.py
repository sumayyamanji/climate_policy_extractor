from typing import List, Dict, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from sklearn.metrics import precision_score, recall_score, f1_score
from climate_policy_extractor.extraction import ExtractedPolicy

@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics at different levels."""
    precision: float
    recall: float
    f1_score: float
    level: str  # 'document', 'page', or 'paragraph'
    details: Optional[Dict] = None

class PolicyEvaluator:
    def __init__(self):
        """Initialize the policy evaluator."""
        self.metrics_cache = {}  # Cache for computed metrics

    def evaluate_document(self,
                      extracted_policies: List[ExtractedPolicy],
                      ground_truth: List[Dict],
                      paragraph_id: Optional[str] = None,
                      threshold: float = 0.7) -> EvaluationMetrics:

        """
        Evaluate document-level precision of extracted policies.
        
        Args:
            extracted_policies: List of automatically extracted policies
            ground_truth: List of manually annotated policies
            threshold: Similarity threshold for matching
            
        Returns:
            EvaluationMetrics for document-level evaluation
        """
        # Convert policies to comparable format
        extracted = self._policies_to_comparable(extracted_policies)
        truth = self._policies_to_comparable(ground_truth)
        
        # Calculate matches
        matches = self._find_matches(extracted, truth, threshold)
        
        # Calculate metrics
        precision = len(matches) / len(extracted) if extracted else 0
        recall = len(matches) / len(truth) if truth else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return EvaluationMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1,
            level='document',
            details={
                'num_extracted': len(extracted),
                'num_truth': len(truth),
                'num_matches': len(matches)
            }
        )

    def evaluate_page(self,
                     extracted_policies: List[ExtractedPolicy],
                     ground_truth: List[Dict],
                     page_numbers: List[int],
                     threshold: float = 0.7) -> List[EvaluationMetrics]:
        """
        Evaluate page-level precision of extracted policies.
        
        Args:
            extracted_policies: List of extracted policies
            ground_truth: List of ground truth policies
            page_numbers: List of page numbers to evaluate
            threshold: Similarity threshold
            
        Returns:
            List of EvaluationMetrics, one per page
        """
        page_metrics = []
        
        for page in page_numbers:
            # Filter policies by page
            page_extracted = [p for p in extracted_policies if self._get_page(p) == page]
            page_truth = [p for p in ground_truth if p.get('page_number') == page]
            
            # Evaluate page
            metrics = self.evaluate_document(page_extracted, page_truth, threshold)
            metrics.level = 'page'
            metrics.details['page_number'] = page
            page_metrics.append(metrics)
        
        return page_metrics

    def evaluate_paragraph(self,
                         extracted_policies: List[ExtractedPolicy],
                         ground_truth: List[Dict],
                         threshold: float = 0.7) -> List[EvaluationMetrics]:
        """
        Evaluate paragraph-level precision of extracted policies.
        
        Args:
            extracted_policies: List of extracted policies
            ground_truth: List of ground truth policies
            threshold: Similarity threshold
            
        Returns:
            List of EvaluationMetrics, one per paragraph
        """
        # Group policies by paragraph
        extracted_by_para = self._group_by_paragraph(extracted_policies)
        truth_by_para = self._group_by_paragraph(ground_truth)
        
        para_metrics = []
        
        # Evaluate each paragraph
        all_paras = set(extracted_by_para.keys()) | set(truth_by_para.keys())
        for para in all_paras:
            para_extracted = extracted_by_para.get(para, [])
            para_truth = truth_by_para.get(para, [])
            
            metrics = self.evaluate_document(para_extracted, para_truth, threshold)
            metrics.level = 'paragraph'
            metrics.details['paragraph_id'] = para
            para_metrics.append(metrics)
        
        return para_metrics

    def _policies_to_comparable(self, 
                              policies: List[Dict]) -> List[Dict]:
        """Convert policies to a standardized format for comparison."""
        comparable = []
        for policy in policies:
            if isinstance(policy, ExtractedPolicy):
                policy = vars(policy)
            comparable.append({
                'target_type': policy.get('target_type', ''),
                #'target_value': policy.get('target_value', 0.0),
                #'target_year': policy.get('target_year', 0),
                'paragraph_id': policy.get('paragraph_id', 'unknown'),
                'target_unit': policy.get('target_unit', '')
            })
        return comparable

    def _find_matches(self,
                     extracted: List[Dict],
                     truth: List[Dict],
                     threshold: float) -> List[Tuple[Dict, Dict]]:
        """Find matching pairs between extracted and ground truth policies."""
        matches = []
        for ext in extracted:
            for tr in truth:
                if self._policies_match(ext, tr, threshold):
                    matches.append((ext, tr))
        return matches

    def _policies_match(self, policy1: Dict, policy2: Dict, threshold: float) -> bool:
        if (
            policy1.get("paragraph_id") == policy2.get("paragraph_id") and
            policy1.get("target_type") == policy2.get("target_type")
        ):
            return True
        else:
            print("❌ No match:", policy1, policy2)
            return False




    def _get_page(self, policy: ExtractedPolicy) -> Optional[int]:
        """Get the page number for a policy."""
        # Implementation depends on how page information is stored
        return None

    def _group_by_paragraph(self, policies: List) -> Dict[str, List]:
        grouped = {}
        for policy in policies:
            para_id = getattr(policy, 'paragraph_id', 'unknown')  # ✅ fix here
            if para_id not in grouped:
                grouped[para_id] = []
            grouped[para_id].append(policy)
        return grouped


    def summarize_metrics(self,
                         metrics_list: List[EvaluationMetrics],
                         level: str) -> Dict:
        """
        Summarize metrics across multiple evaluations.
        
        Args:
            metrics_list: List of EvaluationMetrics objects
            level: The level of evaluation ('document', 'page', 'paragraph')
            
        Returns:
            Dictionary with summary statistics
        """
        if not metrics_list:
            return {
                'level': level,
                'avg_precision': 0.0,
                'avg_recall': 0.0,
                'avg_f1': 0.0,
                'std_precision': 0.0,
                'std_recall': 0.0,
                'std_f1': 0.0
            }
        
        precisions = [m.precision for m in metrics_list]
        recalls = [m.recall for m in metrics_list]
        f1s = [m.f1_score for m in metrics_list]
        
        return {
            'level': level,
            'avg_precision': np.mean(precisions),
            'avg_recall': np.mean(recalls),
            'avg_f1': np.mean(f1s),
            'std_precision': np.std(precisions),
            'std_recall': np.std(recalls),
            'std_f1': np.std(f1s)
        } 