# 3. Intelligibility: who said the words right

**Core idea:** if a speech recognizer can write down exactly the sentence a voice was asked to say, people can
probably understand it too. We used two Portuguese recognizers, and the most interesting result is a case where
they disagree completely.

## The analogy: dictation

You read a sentence aloud and a stenographer types it. Count the words that differ from the original: that's the
word error rate. A clear speaker scores near 0%. But a stenographer who knows the language very well may also
*guess* a word you swallowed, and score you better than you deserve.

## The real numbers

Word error rate over the 30 sentences (seeds averaged per sentence; 95% confidence interval):

| Engine | NVIDIA FastConformer (pt) | Parakeet fine-tuned for Portuguese |
|---|---|---|
| Windows Maria | 0.9% [0.0, 2.0] | 2.2% [0.2, 5.1] |
| **Pocket TTS** | **4.4% [1.9, 7.8]** | **2.9% [1.0, 5.5]** |
| Pocket TTS 24L | 22.8% [15.7, 30.9] | 4.2% [1.7, 7.2] |
| MOSS-TTS-Nano | 33.8% [26.8, 41.3] | 23.7% [17.4, 30.5] |

**MOSS garbles words, and both recognizers agree** (they rank its clips the same way: correlation 0.83):

```
asked:  "O rato roeu a roupa do rei de Roma."
NVIDIA: "O ato acoado Ruma"
asked:  "O banco abre às dez horas e fecha às quatro da tarde."
NVIDIA: "O bango as de a e feche as quatro quatro cobida tal"
```

## The surprising part: the recognizer decides the verdict

For **Pocket TTS 24L**, NVIDIA's recognizer finds 22.8% wrong words and the Portuguese Parakeet only 4.2%, and
clip by clip they don't agree at all (correlation 0.03):

```
asked:    "Mesmo assim, os três amigos chegaram cedo à estação."
NVIDIA:   "Mesm assimos trê amigos chegara cedo estaç."            78% wrong
Parakeet: "Mesmo assim, os três amigos chegaram cedo à estação."   0% wrong
```

NVIDIA hears the word endings cut off. Two explanations fit:

- **The 24-layer model swallows the ends of words**, and the Parakeet model, fine-tuned partly on synthetic speech,
  fills them back in from context, like the stenographer who guesses;
- **or NVIDIA's model is simply less robust** to this voice, and the speech is fine.

The numbers can't tell these apart. Only people listening can, which is why a listening test is the paper's main
missing piece. Meanwhile, reporting a single recognizer would have produced either "Pocket 24L is as clear as Pocket"
or "Pocket 24L garbles a fifth of the words", depending on which one we happened to pick.

## One more caution: chance

Pocket 24L and MOSS sample their output, so the same sentence read twice (two random seeds) comes out differently.
The word error rate of a sentence changed by **17 percentage points** on average between seeds for Pocket 24L and
**20** for MOSS, against **3** for Pocket TTS. A one-shot test of the first two would be close to a coin toss.

**Bottom line:** Pocket TTS and the system voice say the words right; MOSS doesn't; Pocket 24L depends on whom you
ask, so intelligibility claims should always name the recognizer, and ideally use two.
