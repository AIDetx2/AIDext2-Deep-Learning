# Deep Learning

## Text Representation Layer
- Word Embeddings: WordPiece, BPE(Embedding Layer)
- PreTrained Transformers (BERT)

```
[      Input Text      ]
           ↓
[      Tokenizer       ]
           ↓
[ Pretrained Transformer ]
           ↓
[    Pooling Layer     ]
           ↓
[    Dense Layer(s)    ]
           ↓
[     Output Layer     ]

```

```

TEXT
 ↓
Tokenizer
 ↓
Token IDs (512)
 ↓
DistilBERT
 ↓
[CLS embedding] (768)
 ↓
Dropout (0.3)
 ↓
Linear (768 → 256)
 ↓
ReLU
 ↓
Dropout (0.1)
 ↓
Linear (256 → 1)
 ↓
Logit
 ↓
Sigmoid (implicit in loss)
 ↓
Prediction (AI / Human)

```





### Lightweight Deep Model Version

- Instead of using Bert use simpler layers such as the CNN LSTM/BiLSTM (could be faster, but maybe would have worst performance)

class balance???

Multi class or 2 models???