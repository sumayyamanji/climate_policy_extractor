import os
import numpy as np
import torch
import psutil
import time
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict
from climate_policy_extractor.models import get_db_session, DocChunk
import logging
import json
import gc
import argparse

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    def __init__(self):
        try:
            database_url = "postgresql://climate:climate@localhost:5433/climate"
            self.session = get_db_session(database_url)
            logger.info("✅ Connected to database successfully")
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise

        self.models = {
            "climate": {
                "name": "climatebert/distilroberta-base-climate-f"
            },
            "general": {
                "name": "distilbert-base-uncased"  # Using the official DistilBERT model
            }
        }

        # Load tokenizers and models
        for key, config in self.models.items():
            logger.info(f"🔧 Loading {key} model...")
            try:
                logger.info(f"Loading tokenizer for {key} model from {config['name']}...")
                config["tokenizer"] = AutoTokenizer.from_pretrained(config["name"], local_files_only=False)
                logger.info(f"✅ Loaded tokenizer for {key} model")
                
                logger.info(f"Loading model for {key} from {config['name']}...")
                config["model"] = AutoModel.from_pretrained(config["name"], output_hidden_states=True)
                logger.info(f"✅ Loaded model for {key} model")
                
                # Move model to GPU if available
                if torch.cuda.is_available():
                    config["model"] = config["model"].cuda()
                    logger.info(f"Moved {key} model to GPU")
                
                # Set model to evaluation mode
                config["model"].eval()
                logger.info(f"✅ {key} model initialized and ready")
            except Exception as e:
                logger.error(f"Failed to load {key} model: {str(e)}")
                logger.error(f"Full error details for {key} model:", exc_info=True)
                raise

    def get_embeddings(self, text: str, model_type: str = 'climate') -> np.ndarray:
        """Generate mean pooled embeddings for a given text."""
        try:
            logger.info(f"Generating embeddings for text using {model_type} model: {text[:50]}...")
            
            if model_type not in self.models:
                logger.error(f"Model type {model_type} not found in available models: {list(self.models.keys())}")
                raise ValueError(f"Invalid model type: {model_type}")
                
            tokenizer = self.models[model_type]["tokenizer"]
            model = self.models[model_type]["model"]
            
            logger.info(f"Tokenizing text with {model_type} tokenizer...")
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            logger.info(f"Tokenization complete. Input shape: {inputs['input_ids'].shape}")
            
            # Move inputs to GPU if model is on GPU
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
                logger.info(f"Moved inputs to GPU for {model_type} model")
            
            logger.info(f"Generating embeddings with {model_type} model...")
            with torch.no_grad():
                outputs = model(**inputs)
            
            embeddings = outputs[0].mean(dim=1).squeeze()
            logger.info(f"Generated embeddings shape: {embeddings.shape}")
            
            if torch.cuda.is_available():
                embeddings = embeddings.cpu()
                logger.info(f"Moved embeddings back to CPU for {model_type} model")
                
            result = embeddings.numpy()
            logger.info(f"Final embedding shape for {model_type}: {result.shape}")
            return result
            
        except Exception as e:
            logger.error(f"Error generating embeddings for {model_type} model: {str(e)}")
            logger.error("Full error details:", exc_info=True)
            raise

    def evaluate_efficiency(self, test_texts: List[str]) -> Dict:
        """Measure processing time and memory usage for each model."""
        results = {}

        for model_type in self.models:
            logger.info(f"\n{'='*50}\nEvaluating efficiency for {model_type} model\n{'='*50}")
            try:
                times, memory = [], []

                for i, text in enumerate(test_texts):
                    logger.info(f"\nProcessing text {i+1}/{len(test_texts)} for {model_type} model")
                    try:
                        # Clear memory before each measurement
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats()
                        
                        # Get initial memory state
                        proc = psutil.Process()
                        mem_before = proc.memory_info().rss / 1024 / 1024  # Convert to MB
                        logger.info(f"Initial memory usage: {mem_before:.2f} MB")
                        
                        # Time the embedding generation
                        start = time.time()
                        _ = self.get_embeddings(text, model_type)
                        end = time.time()
                        
                        # Get memory usage after embedding
                        mem_after = proc.memory_info().rss / 1024 / 1024  # Convert to MB
                        logger.info(f"Final memory usage: {mem_after:.2f} MB")
                        
                        # Calculate memory difference
                        mem_used = mem_after - mem_before
                        
                        # Add GPU memory if available
                        if torch.cuda.is_available():
                            gpu_mem = torch.cuda.max_memory_allocated() / 1024 / 1024  # Convert to MB
                            mem_used += gpu_mem
                            logger.info(f"GPU memory used: {gpu_mem:.2f} MB")
                        
                        proc_time = end - start
                        logger.info(f"Processing time: {proc_time:.4f} seconds")
                        logger.info(f"Total memory used: {mem_used:.2f} MB")
                        
                        times.append(proc_time)
                        memory.append(mem_used)
                        
                    except Exception as e:
                        logger.error(f"Error processing text for {model_type} model: {str(e)}")
                        logger.error("Full error details:", exc_info=True)
                        continue
                    finally:
                        # Clear memory after measurement
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                if times and memory:
                    results[f"{model_type}_model"] = {
                        "processing_time": float(np.mean(times)),
                        "memory_usage": float(np.mean(memory))
                    }
                    logger.info(f"\nResults for {model_type} model:")
                    logger.info(f"Average processing time: {np.mean(times):.4f} seconds")
                    logger.info(f"Average memory usage: {np.mean(memory):.2f} MB")
                else:
                    raise Exception(f"No valid measurements for {model_type} model")
                    
            except Exception as e:
                logger.error(f"Error evaluating {model_type} model: {e}")
                results[f"{model_type}_model"] = {
                    "processing_time": 0,
                    "memory_usage": 0
                }

        return results

    def analyze_climate_understanding(self, climate_terms: List[str]) -> Dict:
        """Explore each model's understanding of climate terms via cosine similarity."""
        results = {k: {"similarities": [], "terms": [], "embeddings": {}} for k in self.models}

        for model_type in self.models:
            logger.info(f"Analyzing {model_type} model understanding...")
            
            # Get embeddings for all climate terms at once
            term_embeddings = []
            for term in climate_terms:
                try:
                    term_emb = self.get_embeddings(term, model_type)
                    term_embeddings.append(term_emb)
                    # Store embeddings for future use - convert to native Python float
                    results[model_type]["embeddings"][term] = term_emb.astype(float).tolist()
                    logger.info(f"Generated embedding for term: {term}")
                except Exception as e:
                    logger.error(f"Error getting embedding for {term}: {e}")
                    term_embeddings.append(None)
            
            # Get a broader set of tokens to compare against
            tokenizer = self.models[model_type]["tokenizer"]
            logger.info("Finding relevant tokens...")
            
            # Get common words from the vocabulary
            vocab_tokens = list(tokenizer.vocab.keys())
            # Filter out special tokens and very short tokens
            relevant_tokens = [
                token for token in vocab_tokens
                if len(token) > 3  # Filter out very short tokens
                and not token.startswith('Ġ')  # Remove tokenizer artifacts
                and not token.startswith('Ċ')
                and not token.startswith('Ĉ')
                and not token.startswith('Ġġ')
                and not token.startswith('<')  # Remove special tokens
                and not token.endswith('>')
            ][:5000]  # Take first 5000 tokens
            
            logger.info(f"Found {len(relevant_tokens)} relevant tokens")
            
            # Get embeddings for all tokens at once
            token_embeddings = {}
            for token in relevant_tokens:
                try:
                    token_emb = self.get_embeddings(token, model_type)
                    token_embeddings[token] = token_emb
                except Exception as e:
                    logger.error(f"Error getting embedding for token {token}: {e}")
                    continue
            
            logger.info(f"Generated embeddings for {len(token_embeddings)} tokens")
            
            # Calculate similarities
            for term, term_emb in zip(climate_terms, term_embeddings):
                if term_emb is None:
                    logger.warning(f"Skipping {term} due to missing embedding")
                    continue
                    
                similarities = []
                for token, token_emb in token_embeddings.items():
                    try:
                        sim = float(np.dot(term_emb, token_emb) / (np.linalg.norm(term_emb) * np.linalg.norm(token_emb)))
                        similarities.append((token, sim))
                    except Exception as e:
                        logger.error(f"Error calculating similarity for {term} and {token}: {e}")
                        continue
                
                if not similarities:
                    logger.warning(f"No similarities found for {term}")
                    continue
                    
                top_terms = sorted(similarities, key=lambda x: x[1], reverse=True)[:10]  # Increased to top 10
                results[model_type]["terms"].append({
                    "query": term,
                    "similar_terms": [(t, float(s)) for t, s in top_terms]
                })
                results[model_type]["similarities"].extend([float(sim) for _, sim in top_terms])
                
                logger.info(f"Found similar terms for '{term}': {[t for t, _ in top_terms[:3]]}")  # Show top 3 in logs

        # Save results to a JSON file
        os.makedirs("outputs", exist_ok=True)
        output_file = os.path.join("outputs", "climate_understanding.json")
        try:
            with open(output_file, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"✅ Saved climate understanding results to {output_file}")
        except Exception as e:
            logger.error(f"Failed to save results to {output_file}: {e}")
            
        return results

    def visualize_results(self, efficiency_results: Dict):
        """Plot efficiency metrics."""
        os.makedirs("outputs", exist_ok=True)
        models = ['climate', 'general']
        bar_width = 0.35

        # Plot Efficiency
        metrics = ['processing_time', 'memory_usage']
        x = np.arange(len(metrics))
        plt.figure(figsize=(10, 5))

        # Add debug logging
        logger.info("Plotting efficiency metrics...")
        logger.info(f"Efficiency results: {efficiency_results}")

        for i, model in enumerate(models):
            model_key = f"{model}_model"
            if model_key in efficiency_results:
                values = [float(efficiency_results[model_key][m]) for m in metrics]
                logger.info(f"{model} model values: {values}")
                plt.bar(x + i * bar_width, values, bar_width, label=model)
            else:
                logger.warning(f"No efficiency results for {model} model")

        plt.xticks(x + bar_width / 2, metrics)
        plt.ylabel("Value")
        plt.title("Efficiency Metrics Comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig("outputs/efficiency_metrics.png")
        plt.close()

def main():
    """Run model evaluation with sample queries and climate terms."""
    parser = argparse.ArgumentParser(description='Run model evaluations')
    parser.add_argument('--evaluation', choices=['efficiency', 'climate', 'all'], 
                      default='all', help='Which evaluation to run')
    args = parser.parse_args()
    
    try:
        evaluator = ModelEvaluator()
        
        # Climate terms for analysis
        climate_terms = [
            "emissions", "carbon", "climate change", "net zero",
            "greenhouse gas", "carbon neutral", "renewable energy",
            "mitigation", "adaptation", "climate action"
        ]
        
        # Test texts for efficiency evaluation
        test_texts = [
            "This is a short test text for efficiency measurement.",
            "This is a medium length test text that contains more words and should take slightly longer to process for efficiency measurement.",
            "This is a longer test text that contains many more words and should take even longer to process for efficiency measurement. It includes climate-related terms like emissions, carbon, and renewable energy to make it more representative of actual use cases."
        ]
        
        logger.info("Starting model evaluation...")
        
        results = {}
        
        if args.evaluation in ['climate', 'all']:
            # Run the climate understanding analysis
            logger.info("Analyzing climate understanding...")
            results['climate_understanding'] = evaluator.analyze_climate_understanding(climate_terms)
            logger.info("✅ Climate understanding analysis complete")
        
        if args.evaluation in ['efficiency', 'all']:
            # Run efficiency evaluation
            logger.info("Evaluating model efficiency...")
            results['efficiency'] = evaluator.evaluate_efficiency(test_texts)
            logger.info("✅ Efficiency evaluation complete")
        
        # Print results based on what was run
        if 'efficiency' in results:
            print("\nEfficiency Analysis:")
            for model_type, metrics in results['efficiency'].items():
                print(f"\n{model_type}:")
                print(f"  - Average processing time: {metrics['processing_time']:.4f} seconds")
                print(f"  - Average memory usage: {metrics['memory_usage']:.2f} MB")
        
        if 'climate_understanding' in results:
            print("\nClimate Term Analysis:")
            for model_type, data in results['climate_understanding'].items():
                print(f"\n{model_type.upper()} Model Most Similar Terms:")
                for term_data in data["terms"]:
                    print(f"\n{term_data['query']}:")
                    for term, similarity in term_data["similar_terms"]:
                        print(f"  - {term:<20} (similarity: {similarity:.4f})")
        
        # Save results to files
        os.makedirs("outputs", exist_ok=True)
        if 'climate_understanding' in results:
            with open("outputs/climate_understanding.json", "w") as f:
                json.dump(results['climate_understanding'], f, indent=2)
            print(f"\nFull results saved to outputs/climate_understanding.json")
        
    except Exception as e:
        logger.error(f"An error occurred during evaluation: {e}")
        raise

if __name__ == "__main__":
    main()
