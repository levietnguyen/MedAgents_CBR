"""
MedAgents with Case-Based Reasoning Memory Integration
Integrates CBR memory at three key stages:
1. Stage i→ii: Expert Gathering → Analysis Proposition (retrieval & priming)
2. Stage iv: Collaborative Consultation (targeted recall on contention) 
3. Stage v: Decision Making (retention & labeling)
"""

from __future__ import annotations

import os
import sys
import json
import re
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import tiktoken

from transformers import AutoTokenizer, AutoModel
import torch

# Import original MedAgents components
from data_utils import MyDataset
from api_utils import api_handler
from prompt_generator import *
from utils import cleansing_analysis, cleansing_syn_report, cleansing_voting, cleansing_final_output, transform_dict2text

# Memory system imports (similar to no_parametric_cbr.py)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "memory"))
if MEMORY_DIR not in sys.path:
    sys.path.insert(0, MEMORY_DIR)

# Memory configuration
MEMORY_JSONL_PATH = os.getenv("MEDAGENTS_MEMORY_PATH", "./memory/medagents_cases.jsonl")
MEMORY_KEY_FIELD = os.getenv("MEMORY_KEY_FIELD", "question")
MEMORY_VALUE_FIELD = os.getenv("MEMORY_VALUE_FIELD", "reasoning_trace")
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "6"))
MEMORY_DEVICE = os.getenv("MEMORY_DEVICE", "auto")
MEMORY_MAX_LENGTH = int(os.getenv("MEMORY_MAX_LENGTH", "256"))

# Initialize memory components
logger = logging.getLogger(__name__)

try:
    from memory.np_memory import load_jsonl as mem_load_jsonl, extract_pairs as mem_extract_pairs, retrieve as mem_retrieve
    
    # Load sentence transformer for memory retrieval
    memo_tokenizer = AutoTokenizer.from_pretrained("princeton-nlp/sup-simcse-bert-base-uncased")
    memo_model = AutoModel.from_pretrained("princeton-nlp/sup-simcse-bert-base-uncased")
    
    # Try to use CUDA if available
    if torch.cuda.is_available() and MEMORY_DEVICE in ["auto", "cuda"]:
        memo_model = memo_model.to('cuda')
        logger.info("Memory model loaded on CUDA")
    else:
        memo_model = memo_model.to('cpu')
        logger.info("Memory model loaded on CPU")
        
except Exception as e:
    logger.warning(f"Memory system not available: {e}")
    mem_load_jsonl = mem_extract_pairs = mem_retrieve = None
    memo_tokenizer = memo_model = None


@dataclass
class MedAgentsCase:
    """Structure for a medical case in memory"""
    question: str
    question_domains: List[str]
    reasoning_trace: str  # Combined report + discussion history
    final_answer: str
    correctness: int  # 0 or 1
    metadata: Dict[str, Any] = None


class MedAgentsMemory:
    """Memory system for MedAgents with CBR capabilities"""
    
    def __init__(self, memory_path: str = MEMORY_JSONL_PATH):
        self.memory_path = memory_path
        self._memory_items: List[Dict] = []
        self._memory_pairs: List[Tuple[str, str]] = []
        
        # Load existing memory
        self._load_memory()
    
    def _load_memory(self):
        """Load memory from JSONL file"""
        if not mem_load_jsonl or not mem_extract_pairs:
            logger.warning("Memory functions not available")
            return
            
        try:
            if os.path.exists(self.memory_path):
                self._memory_items = mem_load_jsonl(self.memory_path) or []
                self._memory_pairs = mem_extract_pairs(
                    self._memory_items, 
                    MEMORY_KEY_FIELD, 
                    MEMORY_VALUE_FIELD
                ) or []
                logger.info(f"Loaded {len(self._memory_items)} cases from {self.memory_path}")
            else:
                logger.info(f"Memory file not found: {self.memory_path}. Starting with empty memory.")
                os.makedirs(os.path.dirname(self.memory_path), exist_ok=True)
        except Exception as e:
            logger.error(f"Failed to load memory: {e}")
    
    def retrieve_similar_cases(self, query: str, top_k: int = MEMORY_TOP_K) -> List[Dict]:
        """Retrieve similar cases for a given query"""
        if not mem_retrieve or not self._memory_pairs or not memo_tokenizer or not memo_model:
            return []
            
        try:
            results = mem_retrieve(
                task=query,
                pairs=self._memory_pairs,
                tokenizer=memo_tokenizer,
                model=memo_model,
                device_str=MEMORY_DEVICE,
                top_k=top_k,
                max_length=MEMORY_MAX_LENGTH,
            )
            return results or []
        except Exception as e:
            logger.warning(f"Memory retrieval failed: {e}")
            return []
    
    def add_case(self, case: MedAgentsCase):
        """Add a new case to memory"""
        try:
            case_dict = {
                "question": case.question,
                "question_domains": case.question_domains,
                "reasoning_trace": case.reasoning_trace,
                "final_answer": case.final_answer,
                "correctness": case.correctness,
                "metadata": case.metadata or {}
            }
            
            # Append to memory file
            with open(self.memory_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(case_dict, ensure_ascii=False) + "\n")
            
            # Update in-memory structures
            self._memory_items.append(case_dict)
            if mem_extract_pairs:
                new_pairs = mem_extract_pairs([case_dict], MEMORY_KEY_FIELD, MEMORY_VALUE_FIELD)
                if new_pairs:
                    self._memory_pairs.extend(new_pairs)
            
            logger.info(f"Added new case to memory. Total cases: {len(self._memory_items)}")
            
        except Exception as e:
            logger.error(f"Failed to add case to memory: {e}")


def build_memory_prompt_for_experts(question: str, domain: str, retrieved_cases: List[Dict]) -> str:
    """Build memory-enhanced prompt for expert analysis (Stage i→ii)"""
    if not retrieved_cases:
        return ""
    
    # Filter cases relevant to the specific domain if possible
    domain_relevant_cases = []
    general_cases = []
    
    for case in retrieved_cases:
        case_domains = case.get('question_domains', [])
        if isinstance(case_domains, str):
            case_domains = [case_domains]
        
        if domain.lower() in [d.lower() for d in case_domains]:
            domain_relevant_cases.append(case)
        else:
            general_cases.append(case)
    
    # Prioritize domain-relevant cases
    relevant_cases = domain_relevant_cases[:3] + general_cases[:3]
    relevant_cases = relevant_cases[:4]  # Limit to 4 cases total
    
    if not relevant_cases:
        return ""
    
    memory_prompt = f"\n--- SIMILAR CASES FROM MEMORY ---\n"
    memory_prompt += f"Based on past similar cases, here are some relevant insights for {domain} domain:\n\n"
    
    for i, case in enumerate(relevant_cases, 1):
        correctness = "✓ CORRECT" if case.get('correctness', 0) == 1 else "✗ INCORRECT"
        memory_prompt += f"Case {i} ({correctness}):\n"
        memory_prompt += f"Question: {case.get('question', '')[:150]}...\n"
        
        # Extract relevant parts of reasoning trace
        reasoning = case.get('reasoning_trace', '')
        if len(reasoning) > 300:
            reasoning = reasoning[:300] + "..."
        memory_prompt += f"Key Reasoning: {reasoning}\n"
        memory_prompt += f"Answer: {case.get('final_answer', '')}\n\n"
    
    memory_prompt += "Use these cases to inform your analysis, but focus on the current question's specific details.\n"
    memory_prompt += "--- END MEMORY CASES ---\n\n"
    
    return memory_prompt


def build_contention_memory_prompt(syn_report: str, revision_advice: Dict[str, str], retrieved_cases: List[Dict]) -> str:
    """Build memory prompt for disagreement resolution (Stage iv)"""
    if not retrieved_cases:
        return ""
    
    # Extract key disputed points from revision advice
    disputed_keywords = []
    for domain, advice in revision_advice.items():
        # Simple keyword extraction from advice
        words = re.findall(r'\b\w+\b', advice.lower())
        disputed_keywords.extend([w for w in words if len(w) > 4])
    
    memory_prompt = f"\n--- RELEVANT CASES FOR DISAGREEMENT RESOLUTION ---\n"
    memory_prompt += f"Similar cases that may help resolve the current disagreement:\n\n"
    
    for i, case in enumerate(retrieved_cases[:3], 1):
        correctness = "✓ CORRECT" if case.get('correctness', 0) == 1 else "✗ INCORRECT"
        memory_prompt += f"Case {i} ({correctness}):\n"
        memory_prompt += f"Question: {case.get('question', '')[:100]}...\n"
        
        reasoning = case.get('reasoning_trace', '')
        if len(reasoning) > 200:
            reasoning = reasoning[:200] + "..."
        memory_prompt += f"Resolution: {reasoning}\n\n"
    
    memory_prompt += "Consider how these cases resolved similar disagreements.\n"
    memory_prompt += "--- END CONTENTION MEMORY ---\n\n"
    
    return memory_prompt


def medagents_with_memory_decode(qid, realqid, question, options, gold_answer, handler, args, dataobj, memory_system: MedAgentsMemory):
    """
    Enhanced MedAgents decoding with CBR memory integration
    """
    
    question_domains, options_domains, question_analyses, option_analyses, syn_report, output = "", "", "", "", "", ""
    vote_history, revision_history, syn_repo_history = [], [], []

    if args.method in ["base_direct", "base_cot"]:
        # For baseline methods, no memory integration
        if args.method == "base_direct":
            direct_prompt = get_direct_prompt(question, options)
            output = handler.get_output_multiagent(user_input=direct_prompt, temperature=0, max_tokens=50, system_role="")
            ans, output = cleansing_final_output(output)
        else:  # base_cot
            cot_prompt = get_cot_prompt(question, options)
            output = handler.get_output_multiagent(user_input=cot_prompt, temperature=0, max_tokens=300, system_role="")
            ans, output = cleansing_final_output(output)
        
        # Even for baseline, we can store the case for future learning
        reasoning_trace = output
        correctness = 1 if ans == gold_answer else 0
        case = MedAgentsCase(
            question=question,
            question_domains=[],
            reasoning_trace=reasoning_trace,
            final_answer=ans,
            correctness=correctness
        )
        memory_system.add_case(case)
        
    else:
        # ============= STAGE i: Expert Gathering =============
        # get question domains
        question_classifier, prompt_get_question_domain = get_question_domains_prompt(question)
        raw_question_domain = handler.get_output_multiagent(user_input=prompt_get_question_domain, temperature=0, max_tokens=50, system_role=question_classifier)
        if raw_question_domain == "ERROR.":
            raw_question_domain = "Medical Field: " + " | ".join(["General Medicine" for _ in range(NUM_QD)])
        question_domains = raw_question_domain.split(":")[-1].strip().split(" | ")

        # get option domains
        options_classifier, prompt_get_options_domain = get_options_domains_prompt(question, options)
        raw_option_domain = handler.get_output_multiagent(user_input=prompt_get_options_domain, temperature=0, max_tokens=50, system_role=options_classifier)
        if raw_option_domain == "ERROR.":
            raw_option_domain = "Medical Field: " + " | ".join(["General Medicine" for _ in range(NUM_OD)])
        options_domains = raw_option_domain.split(":")[-1].strip().split(" | ")

        # ============= STAGE i→ii: CBR INTEGRATION POINT 1 =============
        # Retrieve similar cases for memory-enhanced expert analysis
        retrieved_cases = memory_system.retrieve_similar_cases(question, top_k=6)
        logger.info(f"Retrieved {len(retrieved_cases)} similar cases for question analysis")

        # ============= STAGE ii: Analysis Proposition (MEMORY-ENHANCED) =============
        # get question analysis with memory enhancement
        tmp_question_analysis = []
        for _domain in question_domains:
            # Build memory-enhanced prompt
            memory_prompt = build_memory_prompt_for_experts(question, _domain, retrieved_cases)
            
            question_analyzer, prompt_get_question_analysis = get_question_analysis_prompt(question, _domain)
            
            # Inject memory prompt into the analysis
            enhanced_prompt = memory_prompt + prompt_get_question_analysis
            
            raw_question_analysis = handler.get_output_multiagent(
                user_input=enhanced_prompt, 
                temperature=0, 
                max_tokens=400,  # Increased for memory content
                system_role=question_analyzer
            )
            tmp_question_analysis.append(raw_question_analysis)
        question_analyses = cleansing_analysis(tmp_question_analysis, question_domains, 'question')

        # get option analysis with memory enhancement
        tmp_option_analysis = []
        for _domain in options_domains:
            # Build memory-enhanced prompt
            memory_prompt = build_memory_prompt_for_experts(question, _domain, retrieved_cases)
            
            option_analyzer, prompt_get_options_analyses = get_options_analysis_prompt(question, options, _domain, question_analyses)
            
            # Inject memory prompt
            enhanced_prompt = memory_prompt + prompt_get_options_analyses
            
            raw_option_analysis = handler.get_output_multiagent(
                user_input=enhanced_prompt, 
                temperature=0, 
                max_tokens=400,  # Increased for memory content
                system_role=option_analyzer
            )
            tmp_option_analysis.append(raw_option_analysis)
        option_analyses = cleansing_analysis(tmp_option_analysis, options_domains, 'option')

        if args.method == "anal_only":
            answer_prompt = get_final_answer_prompt_analonly(question, options, question_analyses, option_analyses)
            output = handler.get_output_multiagent(user_input=answer_prompt, temperature=0, max_tokens=2500, system_role="")
            ans, output = cleansing_final_output(output)
        else:
            # ============= STAGE iii: Synthesis =============
            # get synthesized report
            q_analyses_text = transform_dict2text(question_analyses, "question", question)
            o_analyses_text = transform_dict2text(option_analyses, "options", options)
            synthesizer, prompt_get_synthesized_report = get_synthesized_report_prompt(q_analyses_text, o_analyses_text)
            raw_synthesized_report = handler.get_output_multiagent(user_input=prompt_get_synthesized_report, temperature=0, max_tokens=2500, system_role=synthesizer)
            syn_report = cleansing_syn_report(question, options, raw_synthesized_report)

            if args.method == "syn_only":
                # final answer derivation
                answer_prompt = get_final_answer_prompt_wsyn(syn_report)
                output = handler.get_output_multiagent(user_input=answer_prompt, temperature=0, max_tokens=2500, system_role="")
                ans, output = cleansing_final_output(output)
            elif args.method == "syn_verif":
                all_domains = question_domains + options_domains
                syn_repo_history = [syn_report]
                hasno_flag = True
                num_try = 0

                # ============= STAGE iv: Collaborative Consultation (MEMORY-ENHANCED) =============
                while num_try < args.max_attempt_vote and hasno_flag:
                    domain_opinions = {}
                    revision_advice = {}
                    num_try += 1
                    hasno_flag = False
                    
                    # Hold a meeting for all domain experts to vote
                    for domain in all_domains:
                        voter, cons_prompt = get_consensus_prompt(domain, syn_report)
                        raw_domain_opi = handler.get_output_multiagent(user_input=cons_prompt, temperature=0, max_tokens=30, system_role=voter)
                        domain_opinion = cleansing_voting(raw_domain_opi)
                        domain_opinions[domain] = domain_opinion
                        
                        if domain_opinion == "no":
                            advice_prompt = get_consensus_opinion_prompt(domain, syn_report)
                            advice_output = handler.get_output_multiagent(user_input=advice_prompt, temperature=0, max_tokens=500, system_role=voter)
                            revision_advice[domain] = advice_output
                            hasno_flag = True
                    
                    # ============= STAGE iv: CBR INTEGRATION POINT 2 =============
                    # If there's disagreement, use memory for contention resolution
                    if hasno_flag and revision_advice:
                        # Retrieve cases relevant to the disagreement
                        disagreement_query = f"{question} disagreement: {' '.join(revision_advice.values())}"
                        contention_cases = memory_system.retrieve_similar_cases(disagreement_query, top_k=4)
                        
                        # Build memory-enhanced revision prompt
                        memory_contention_prompt = build_contention_memory_prompt(syn_report, revision_advice, contention_cases)
                        
                        revision_prompt = get_revision_prompt(syn_report, revision_advice)
                        enhanced_revision_prompt = memory_contention_prompt + revision_prompt
                        
                        revised_analysis = handler.get_output_multiagent(
                            user_input=enhanced_revision_prompt, 
                            temperature=0, 
                            max_tokens=2800,  # Increased for memory content
                            system_role=""
                        )
                        syn_report = cleansing_syn_report(question, options, revised_analysis)
                        revision_history.append(revision_advice)
                        syn_repo_history.append(syn_report)
                    
                    vote_history.append(domain_opinions)
                
                # ============= STAGE v: Decision Making =============
                # final answer derivation
                answer_prompt = get_final_answer_prompt_wsyn(syn_report)
                output = handler.get_output_multiagent(user_input=answer_prompt, temperature=0, max_tokens=2500, system_role="")
                ans, output = cleansing_final_output(output)

        # ============= STAGE v: CBR INTEGRATION POINT 3 =============
        # Store the new case in memory for future retrieval
        # Build comprehensive reasoning trace
        reasoning_trace_parts = []
        
        if question_analyses:
            reasoning_trace_parts.append("QUESTION ANALYSES:")
            for domain, analysis in question_analyses.items():
                reasoning_trace_parts.append(f"{domain}: {analysis}")
        
        if option_analyses:
            reasoning_trace_parts.append("OPTION ANALYSES:")
            for domain, analysis in option_analyses.items():
                reasoning_trace_parts.append(f"{domain}: {analysis}")
        
        if syn_report:
            reasoning_trace_parts.append(f"SYNTHESIS: {syn_report}")
        
        if vote_history:
            reasoning_trace_parts.append(f"VOTING HISTORY: {vote_history}")
        
        if revision_history:
            reasoning_trace_parts.append(f"REVISIONS: {revision_history}")
        
        reasoning_trace = "\n".join(reasoning_trace_parts)
        
        # Determine correctness
        correctness = 1 if ans == gold_answer else 0
        
        # Create and store the case
        case = MedAgentsCase(
            question=question,
            question_domains=question_domains,
            reasoning_trace=reasoning_trace,
            final_answer=ans,
            correctness=correctness,
            metadata={
                "options": options,
                "method": args.method,
                "vote_history": vote_history,
                "num_revisions": len(revision_history)
            }
        )
        memory_system.add_case(case)

    # Build final data structure
    data_info = {
        'question': question,
        'options': options,
        'pred_answer': ans,
        'gold_answer': gold_answer,
        'question_domains': question_domains,
        'option_domains': options_domains,
        'question_analyses': question_analyses,
        'option_analyses': option_analyses,
        'syn_report': syn_report,
        'vote_history': vote_history,
        'revision_history': revision_history,
        'syn_repo_history': syn_repo_history,
        'raw_output': output,
        'memory_enhanced': True,
        'similar_cases_count': len(retrieved_cases) if 'retrieved_cases' in locals() else 0
    }
    
    return data_info


def main():
    """Main function to run MedAgents with memory"""
    import argparse
    import tqdm
    from string import punctuation
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', default='chatgpt')
    parser.add_argument('--dataset_name', default='MedQA')
    parser.add_argument('--dataset_dir', default='./datasets/MedQA/')
    parser.add_argument('--start_pos', type=int, default=0)
    parser.add_argument('--end_pos', type=int, default=50)
    parser.add_argument('--output_files_folder', default='./outputs/MedQA')
    parser.add_argument('--method', type=str, default='syn_verif', 
                       choices=['syn_verif', 'syn_only', 'anal_only', 'base_direct', 'base_cot'])
    parser.add_argument('--max_attempt_vote', type=int, default=3)
    parser.add_argument('--memory_path', type=str, default='./memory/medagents_cases.jsonl',
                       help='Path to memory JSONL file')
    
    args = parser.parse_args()
    
    print("Running MedAgents with Memory Integration")
    print(args)

    # Initialize handler
    if args.model_name in ['instructgpt', 'newinstructgpt', 'chatgpt', 'gpt4']:
        handler = api_handler(args.model_name)
    else:
        raise ValueError(f"Unsupported model: {args.model_name}")

    # Initialize memory system
    memory_system = MedAgentsMemory(args.memory_path)

    # Initialize dataset
    dataobj = MyDataset('test', args, traindata_obj=None)

    # Set test range
    end_pos = len(dataobj) if args.end_pos == -1 else args.end_pos
    test_range = range(args.start_pos, end_pos)

    # Set output file name
    exact_output_file = f"{args.output_files_folder}/{args.model_name}-{args.method}-memory"
    os.makedirs(args.output_files_folder, exist_ok=True)

    print(f"Processing {len(test_range)} questions with memory integration...")
    print(f"Memory loaded: {len(memory_system._memory_items)} existing cases")
    print(f"Output file: {exact_output_file}")

    for idx in tqdm.tqdm(test_range, desc=f"{args.start_pos} ~ {end_pos}"):
        try:
            raw_sample = dataobj.get_by_idx(idx)
            question = raw_sample['question'] if raw_sample['question'][-1] in punctuation else raw_sample['question'] + '?'
            
            realqid = idx
            if args.dataset_name in ['MedQA', 'MedMCQA'] or 'MMLU' in args.dataset_name:
                options = raw_sample['options']
                gold_answer = raw_sample['answer_idx']
                data_info = medagents_with_memory_decode(idx, realqid, question, options, gold_answer, handler, args, dataobj, memory_system)
            elif args.dataset_name == 'PubMedQA':
                question = raw_sample['context'] + ' ' + question
                options = raw_sample['options']
                gold_answer = raw_sample['answer_idx']
                data_info = medagents_with_memory_decode(idx, realqid, question, options, gold_answer, handler, args, dataobj, memory_system)
            elif args.dataset_name in ['MedicationQA']:
                options = ''
                gold_answer = raw_sample['answer_idx']
                data_info = medagents_with_memory_decode(idx, realqid, question, options, gold_answer, handler, args, dataobj, memory_system)

            # Save result
            record = json.dumps(data_info, ensure_ascii=False)
            with open(exact_output_file, 'a', encoding='utf-8') as f:
                f.write(record + '\n')
                
        except Exception as e:
            logger.error(f"Error processing question {idx}: {e}")
            continue

    print(f"Completed processing. Final memory size: {len(memory_system._memory_items)} cases")


if __name__ == '__main__':
    main()