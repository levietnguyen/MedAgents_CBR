# MedAgents with Memory Integration

A memory-enhanced medical question answering system that combines multi-agent collaboration with Case-Based Reasoning (CBR) to improve diagnostic accuracy and reasoning quality.

## 🎯 Overview

This project extends the original MedAgents framework by integrating a sophisticated memory system that learns from past medical cases. The system uses Case-Based Reasoning to retrieve and leverage similar historical cases during the diagnostic process, leading to more informed and accurate medical reasoning.

## 🔬 Key Features

- **Multi-Agent Medical Reasoning**: Simulates collaboration between domain-specific medical experts
- **Case-Based Memory**: Learns from past cases and retrieves relevant examples during reasoning
- **Three-Stage Memory Integration**:
  1. **Expert Priming**: Retrieves similar cases before expert analysis
  2. **Consultation Support**: Provides memory guidance during disagreements
  3. **Knowledge Retention**: Stores new cases with outcomes for future reference
- **Adaptive Retrieval**: Uses semantic similarity to find most relevant historical cases
- **Performance Tracking**: Monitors accuracy improvements from memory integration

## 📁 Project Structure

```
MedAgents_CBR/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── medagents_with_memory.py     # Main implementation file
├── run_with_memory.sh          # Execution script
│
├── Core Components/
│   ├── api_utils.py            # API utilities for model interactions
│   ├── data_utils.py           # Data loading and preprocessing
│   ├── prompt_generator.py     # Medical prompt generation
│   └── utils.py                # General utility functions
│
├── Memory System/
│   ├── memory/
│   │   ├── __init__.py         # Memory module initialization
│   │   └── np_memory.py        # Non-parametric memory implementation
│   └── medagents_cases.jsonl   # Stored case database (generated)
│
├── Data/
│   └── datasets/
│       └── MedQA/
│           ├── test.jsonl      # Test questions
│           └── prompt_V0.json  # Prompt templates
│
└── Setup/
    └── install_nltk.py         # NLTK setup script
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- OpenAI API key
- Required Python packages (see requirements.txt)

### Installation

1. **Clone and setup**:
   ```bash
   cd nti_project
   pip install -r requirements.txt
   python install_nltk.py
   ```

2. **Configure API key**:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

### Running the System

**Option 1: Use the convenience script**
```bash
./run_with_memory.sh
```

**Option 2: Run directly with custom parameters**
```bash
python medagents_with_memory.py \
    --model_name chatgpt \
    --dataset_name MedQA \
    --method syn_verif \
    --start_pos 0 \
    --end_pos 10 \
    --output_files_folder ./outputs/MedQA \
    --memory_path ./memory/medagents_cases.jsonl
```

## 🧠 Memory Integration Points

### 1. Expert Gathering → Analysis Proposition
- **When**: Before domain experts analyze the question
- **Action**: Retrieve K=4-8 similar cases from memory
- **Purpose**: Prime experts with relevant historical context

### 2. Collaborative Consultation
- **When**: During expert disagreements
- **Action**: Retrieve cases matching disputed rationales
- **Purpose**: Provide evidence-based guidance for resolution

### 3. Decision Making → Knowledge Retention
- **When**: After final answer is produced
- **Action**: Store new case with reasoning trace and outcome
- **Purpose**: Expand knowledge base for future cases

## 📊 Performance Metrics

The system tracks several key metrics:

- **Accuracy**: Percentage of correct diagnoses
- **Memory Utilization**: How often retrieved cases influence decisions
- **Consensus Quality**: Agreement levels among expert agents
- **Reasoning Depth**: Quality of diagnostic explanations

## 🔧 Configuration Options

### Memory Parameters

```python
MEMORY_CONFIG = {
    "top_k": 6,                    # Number of cases to retrieve
    "similarity_threshold": 0.7,    # Minimum similarity for retrieval
    "max_context_length": 4000,     # Maximum context per retrieved case
    "device": "auto"               # CPU/GPU selection
}
```

### Model Parameters

```python
MODEL_CONFIG = {
    "model_name": "chatgpt",       # Base model for agents
    "temperature": 0.1,            # Response randomness
    "max_tokens": 2048,            # Maximum response length
    "timeout": 30                  # API timeout in seconds
}
```

## 📈 Example Output

```json
{
  "question_id": "medqa_001",
  "question": "A 45-year-old man presents with chest pain...",
  "retrieved_cases": [
    {
      "similarity": 0.89,
      "case": "Similar chest pain case with MI outcome",
      "outcome": "correct"
    }
  ],
  "expert_analyses": {
    "cardiology": "Based on retrieved cases, likely MI...",
    "emergency": "Symptoms align with historical pattern..."
  },
  "final_answer": "A",
  "confidence": 0.92,
  "memory_influence": "high"
}
```

## 🔍 Monitoring and Debugging

### Check Memory Growth
```bash
wc -l memory/medagents_cases.jsonl
```

### View Recent Cases
```bash
tail -5 memory/medagents_cases.jsonl | jq .
```

### Compare Performance
```bash
python -c "
import json
baseline = json.load(open('outputs/MedQA/chatgpt-syn_verif'))
memory = json.load(open('outputs/MedQA/chatgpt-syn_verif-memory'))
print(f'Baseline accuracy: {baseline[\"accuracy\"]:.2%}')
print(f'Memory accuracy: {memory[\"accuracy\"]:.2%}')
"
```

## 🛠️ Development

### Adding New Memory Types

1. Extend `memory/np_memory.py` with new retrieval methods
2. Update `medagents_with_memory.py` integration points
3. Add configuration options in the main script

## 📚 References

```bibtex
@article{tang2023MedAgents,
      title={ML-MedAgents: Large Language Models as Collaborators for Zero-shot Medical Reasoning}, 
      author={Xiangru Tang and Anni Zou and Zhuosheng Zhang and Yilun Zhao and Xingyao Zhang and Arman Cohan and Mark Gerstein},
      year={2023},
      journal={arXiv preprint arXiv:2311.10537},
}

@article{zhou2025mementofinetuningllmagents,
      title={Memento: Fine-tuning LLM Agents without Fine-tuning LLMs},
      author={Huichi Zhou and Yihang Chen and Siyuan Guo and Xue Yan and Kin Hei Lee and Zihan Wang and Ka Yiu Lee and Guchun Zhang and Kun Shao and Linyi Yang and Jun Wang},
      journal={arXiv preprint arXiv: 2508.16153},
      url={https://arxiv.org/abs/2508.16153},
      year={2025}
}

@article{huang2025deep,
  title={Deep Research Agents: A Systematic Examination And Roadmap},
  author={Huang, Yuxuan and Chen, Yihang and Zhang, Haozheng and Li, Kang and Fang, Meng and Yang, Linyi and Li, Xiaoguang and Shang, Lifeng and Xu, Songcen and Hao, Jianye and others},
  journal={arXiv preprint arXiv:2506.18096},
  year={2025}
}
```

### Key Papers

- **MedAgents**: Tang et al. (2023) - Foundation work on multi-agent medical reasoning with LLMs
- **Memento**: Zhou et al. (2025) - Memory-enhanced agent fine-tuning methodology that inspired our CBR integration
- **Deep Research Agents**: Huang et al. (2025) - Systematic examination of research agent architectures

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request with detailed description

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.


**Note**: This system is for research purposes. Always consult qualified medical professionals for actual medical decisions.