# Neural Sentence Splitter

Framework basato su modelli Transformer **cased** (`bert-base-cased` di default) per dividere testi arbitrariamente lunghi in inglese in frasi e sotto-frasi autonome (inclusi i confini su `:` e `;`).

## Caratteristiche Principali

1. **Modello Cased (`AutoModelForTokenClassification`)**:
   - Classificazione binaria per token (`0` = non-boundary, `1` = ultimo token di una frase/proposizione, `-100` = token speciali `[CLS]`, `[SEP]`, `[PAD]`).
   - `WeightedTokenClassificationTrainer` con `CrossEntropyLoss` pesata dinamicamente sulle frequenze `[0, 1]` del training set per compensare lo sbilanciamento (~95% vs ~5%).
2. **Allineamento Deterministico Caratteri $\leftrightarrow$ Token (`offset_mapping`)**:
   - Costruzione del dataset e inference basate su `return_offsets_mapping=True` dei Fast Tokenizer.
   - Durante l'inference, la stringa originale viene tagliata esattamente all'indice `end_char = offset_mapping[t][1]` senza mai invocare `tokenizer.decode()`.
3. **Continuità Contestuale e Copertura di `:` e `;`**:
   - Dataset basato su **Universal Dependencies (`en_ewt`)**, raggruppando e concatenando $K \in [2, 10]$ frasi **consecutive appartenenti allo stesso documento**.
   - Pre-split naturale su `: ` e `; ` quando separano due proposizioni valide ($\ge 3$ parole per lato, escludendo orari come `10:30` o URL) + augmentation contestuale (15%).
4. **Inference Iterativa "Una Frase per Volta"**:
   - Pre-slicing del buffer di caratteri, forward pass fino a 512 token, taglio al **primo token predetto come `1`** ($P(y_t=1) \ge \tau$) e avanzamento sul testo residuo, con fallback a due livelli (soft argmax / hard window cut) che garantisce terminazione matematica.
5. **Esportazione in un Singolo File Binario + Model Card Automatica**:
   - Salvataggio dei pesi fine-tunati e dei metadati (`backbone`, `num_labels`, `threshold`) in **un unico file binario** (`.safetensors`, `.pt` o `.bin`), tracciato tramite **Git LFS** (`.gitattributes`).
   - Generazione automatica di `models/MODEL_CARD.md` a fine training con statistiche del dataset e metriche di performance.

---

## Utilizzo Rapido

### 1. Eseguire lo script `main.py` (carica il binario più recente da `models/`)
```bash
uv run python main.py
```

### 2. Addestrare il modello, esportare il singolo binario e generare `MODEL_CARD.md`
```bash
uv run neural-sentence-splitter train --backbone bert-base-cased --epochs 3 --models-dir models --binary-name sentence_splitter.safetensors
```

### 3. Splittare un testo da CLI
```bash
uv run neural-sentence-splitter split --text "Today I played volleyball at the park: once we arrived and set up the court, we had a lot of fun. Will we play again tomorrow?"
```

### 4. Eseguire la test suite (`pytest`)
```bash
uv run pytest
```
