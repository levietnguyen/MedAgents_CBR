"""
Non-Parametric Memory System for MedAgents
Adapted from the memory system in no_parametric_cbr.py
"""

import json
import torch
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModel
import logging

logger = logging.getLogger(__name__)

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load data from a JSONL file"""
    try:
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    except Exception as e:
        logger.error(f"Failed to load JSONL from {file_path}: {e}")
        return []


def extract_pairs(items: List[Dict[str, Any]], key_field: str, value_field: str) -> List[Tuple[str, str]]:
    """Extract key-value pairs from loaded items"""
    pairs = []
    for item in items:
        key = item.get(key_field, "")
        value = item.get(value_field, "")
        if key and value:
            pairs.append((str(key), str(value)))
    return pairs


def get_embeddings(texts: List[str], tokenizer, model, device_str: str = "auto", max_length: int = 256) -> torch.Tensor:
    """Get embeddings for a list of texts using sentence transformer"""
    device = torch.device("cuda" if torch.cuda.is_available() and device_str in ["auto", "cuda"] else "cpu")
    model = model.to(device)
    
    embeddings = []
    batch_size = 32
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        
        # Tokenize
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = model(**inputs)
            # Use CLS token embedding or mean pooling
            batch_embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
            embeddings.append(batch_embeddings.cpu())
    
    if embeddings:
        return torch.cat(embeddings, dim=0)
    else:
        return torch.empty(0, model.config.hidden_size)


def cosine_similarity(query_embedding: torch.Tensor, candidate_embeddings: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity between query and candidates"""
    # Normalize embeddings
    query_norm = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
    candidate_norm = candidate_embeddings / candidate_embeddings.norm(dim=-1, keepdim=True)
    
    # Compute cosine similarity
    similarities = torch.mm(query_norm.unsqueeze(0), candidate_norm.transpose(0, 1))
    return similarities.squeeze(0)


def retrieve(
    task: str,
    pairs: List[Tuple[str, str]],
    tokenizer,
    model,
    device_str: str = "auto",
    top_k: int = 8,
    max_length: int = 256,
) -> List[Dict[str, Any]]:
    """
    Retrieve similar cases using semantic similarity
    
    Args:
        task: Query text to find similar cases for
        pairs: List of (key, value) pairs where key is searchable text
        tokenizer: Tokenizer for the embedding model
        model: The embedding model
        device_str: Device to run on ("auto", "cuda", "cpu")
        top_k: Number of top similar cases to return
        max_length: Maximum sequence length for tokenization
    
    Returns:
        List of similar cases with metadata
    """
    if not pairs:
        return []
    
    try:
        # Extract keys (searchable text) and values
        keys = [pair[0] for pair in pairs]
        values = [pair[1] for pair in pairs]
        
        # Get embeddings for all keys and the query
        all_texts = [task] + keys
        embeddings = get_embeddings(all_texts, tokenizer, model, device_str, max_length)
        
        if embeddings.size(0) == 0:
            return []
        
        # Split query and candidate embeddings
        query_embedding = embeddings[0]
        candidate_embeddings = embeddings[1:]
        
        # Compute similarities
        similarities = cosine_similarity(query_embedding, candidate_embeddings)
        
        # Get top-k indices
        top_k = min(top_k, len(similarities))
        top_indices = torch.topk(similarities, top_k).indices.tolist()
        
        # Build results
        results = []
        for idx in top_indices:
            results.append({
                "line_index": idx,
                "question": keys[idx],
                "plan": values[idx],  # For compatibility with original structure
                "similarity": float(similarities[idx])
            })
        
        return results
        
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return []


class MemoryBank:
    """
    Memory bank for storing and retrieving medical cases
    """
    
    def __init__(
        self,
        memory_path: str,
        key_field: str = "question",
        value_field: str = "reasoning_trace",
        device: str = "auto",
        max_length: int = 256
    ):
        self.memory_path = memory_path
        self.key_field = key_field
        self.value_field = value_field
        self.device = device
        self.max_length = max_length
        
        # Initialize embedding model
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("princeton-nlp/sup-simcse-bert-base-uncased")
            self.model = AutoModel.from_pretrained("princeton-nlp/sup-simcse-bert-base-uncased")
            logger.info("Memory embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self.tokenizer = None
            self.model = None
        
        # Load existing memory
        self.items: List[Dict[str, Any]] = []
        self.pairs: List[Tuple[str, str]] = []
        self.load_memory()
    
    def load_memory(self):
        """Load memory from file"""
        self.items = load_jsonl(self.memory_path)
        self.pairs = extract_pairs(self.items, self.key_field, self.value_field)
        logger.info(f"Loaded {len(self.items)} items from memory")
    
    def retrieve_similar(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        """Retrieve similar cases"""
        if not self.tokenizer or not self.model:
            logger.warning("Embedding model not available")
            return []
        
        return retrieve(
            task=query,
            pairs=self.pairs,
            tokenizer=self.tokenizer,
            model=self.model,
            device_str=self.device,
            top_k=top_k,
            max_length=self.max_length
        )
    
    def add_case(self, case_dict: Dict[str, Any]):
        """Add a new case to memory"""
        try:
            # Append to file
            with open(self.memory_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(case_dict, ensure_ascii=False) + '\n')
            
            # Update in-memory structures
            self.items.append(case_dict)
            new_pairs = extract_pairs([case_dict], self.key_field, self.value_field)
            self.pairs.extend(new_pairs)
            
            logger.info(f"Added case to memory. Total: {len(self.items)}")
            
        except Exception as e:
            logger.error(f"Failed to add case: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics"""
        return {
            "total_cases": len(self.items),
            "memory_path": self.memory_path,
            "key_field": self.key_field,
            "value_field": self.value_field
        }