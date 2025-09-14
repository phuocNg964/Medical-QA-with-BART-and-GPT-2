# Medical QA with BART and GPT2

A Vietnamese medical question-answering system using fine-tuned transformer models (BARTpho and GPT2) to provide accurate medical responses to patient questions.

## 📋 Overview

This project implements and compares two different approaches for Vietnamese medical question answering:
- **BARTpho**: An encoder-decoder model fine-tuned for sequence-to-sequence generation
- **GPT2-Vietnamese**: A decoder-only model adapted for medical QA tasks

## 🎯 Project Structure

```
Medical QA with BART, GPT2/
├── src/
│   ├── Finetuning_BARTpho.ipynb          # BARTpho model training
│   ├── Finetuning_GPT2_small.ipynb       # GPT2 model training  
│   ├── Scratch_Decoder.ipynb             # Custom decoder implementation
│   └── Scratch_Encoder_Decoder.ipynb     # Custom encoder-decoder implementation
├── Question Answering.pdf                # Project documentation
└── README.md
```

## 🚀 Features

- **Multi-model Comparison**: Compare performance between encoder-decoder (BART) and decoder-only (GPT2) architectures
- **Vietnamese Medical Domain**: Specialized for Vietnamese medical terminology and context
- **Comprehensive Evaluation**: ROUGE and BLEU metrics for response quality assessment
- **Fine-tuning Pipeline**: Complete training pipeline with data preprocessing and model optimization

## 📊 Dataset

The project uses the `lqkhoi/viet_med_qa` dataset containing Vietnamese medical Q&A pairs:
- **Training Set**: 4,000 examples
- **Validation Set**: 700 examples  
- **Test Set**: 200-300 examples

### Sample Data
```
Question: "Những ai có nguy cơ cao bị dị vật trong bàng quang?"
Answer: "Những người trong bàng quang có dị vật cao nhất là người có tiền căn phẫu thuật trên hệ niệu hoặc các cơ quan kế cận như mổ sỏi thận, sỏi niệu quản, bướu tử cung..."
```

## 🔧 Models

### 1. BARTpho (vinai/bartpho-syllable)
- **Architecture**: Encoder-Decoder
- **Parameters**: ~400M
- **Training**: 10 epochs with early stopping
- **Best Performance**: 
  - ROUGE-1: 0.4811
  - ROUGE-2: 0.2526
  - BLEU: 0.0478

### 2. GPT2-Vietnamese (NlpHUST/gpt2-vietnamese)
- **Architecture**: Decoder-only
- **Parameters**: ~124M
- **Training**: 8 epochs
- **Performance**:
  - ROUGE-1: 0.3869
  - ROUGE-2: 0.1907
  - BLEU: 0.0296

## 🛠️ Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd "Medical QA with BART, GPT2"
```

2. **Install dependencies**
```bash
pip install torch transformers datasets evaluate rouge_score
pip install tensorboard  # For training visualization
```

3. **GPU Requirements**
- CUDA-compatible GPU recommended
- Minimum 8GB VRAM for training
- T4 GPU or better for optimal performance

## 💻 Usage

### Training BARTpho Model
```bash
jupyter notebook src/Finetuning_BARTpho.ipynb
```

### Training GPT2 Model  
```bash
jupyter notebook src/Finetuning_GPT2_small.ipynb
```

### Key Training Parameters
- **Learning Rate**: 3e-5
- **Batch Size**: 16
- **Max Sequence Length**: 384 (GPT2), 128+256 (BART)
- **Optimizer**: AdamW with weight decay
- **Scheduler**: Linear with warmup

## 📈 Results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU |
|-------|---------|---------|---------|------|
| BARTpho (Before) | 0.3546 | 0.1857 | 0.2419 | 0.0036 |
| BARTpho (After) | 0.4811 | 0.2526 | 0.3153 | 0.0478 |
| GPT2 (Before) | 0.3869 | 0.1907 | 0.2515 | 0.0296 |
| GPT2 (After) | - | - | - | - |

### Key Findings
- **BARTpho** shows superior performance in medical QA tasks
- **Encoder-decoder architecture** better suited for this domain
- **Significant improvement** after fine-tuning on medical data

## 🔍 Model Configurations

### BARTpho Configuration
```python
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.max_length = 256
model.generation_config.num_beams = 4
```

### GPT2 Configuration
```python
model.generation_config.max_new_tokens = 256
model.generation_config.num_beams = 4
model.generation_config.no_repeat_ngram_size = 3
```

## 📝 Data Preprocessing

### Input Format
```
Prompt: "Trả lời câu hỏi sau của bệnh nhân: "
Input: [Prompt] + [Question] + [EOS_TOKEN]
Target: [Answer] + [EOS_TOKEN]
```

### Tokenization Strategy
- **BARTpho**: Separate encoding for questions and answers
- **GPT2**: Concatenated input with masked prompt tokens in loss calculation

## 🎯 Evaluation Metrics

- **ROUGE-1/2/L**: Measures n-gram overlap between generated and reference answers
- **BLEU**: Evaluates translation quality and fluency
- **Manual Inspection**: Qualitative assessment of medical accuracy

## 🚧 Future Improvements

- [ ] Implement retrieval-augmented generation (RAG)
- [ ] Add medical knowledge base integration
- [ ] Expand dataset with more medical specialties
- [ ] Implement multi-turn conversation support
- [ ] Add confidence scoring for answers

## 📚 References

- [BARTpho: Pre-trained Sequence-to-Sequence Models for Vietnamese](https://github.com/VinAIResearch/BARTpho)
- [Vietnamese GPT2](https://huggingface.co/NlpHUST/gpt2-vietnamese)
- [Vietnamese Medical QA Dataset](https://huggingface.co/datasets/lqkhoi/viet_med_qa)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This system is for research and educational purposes only. Medical advice generated should not replace professional medical consultation. Always consult qualified healthcare professionals for medical decisions.

## 📞 Contact

For questions or collaboration opportunities, please open an issue in this repository.

---

**Note**: This project demonstrates the application of transformer models in Vietnamese medical NLP and serves as a foundation for more advanced medical AI systems."# Medical-QA" 
"# Medical-QA-with-BART-and-GPT-2" 
