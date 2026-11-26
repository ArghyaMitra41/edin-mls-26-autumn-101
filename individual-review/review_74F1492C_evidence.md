# Evidence sheet for review_74F1492C (NOT for submission)

This sheet ties each claim in the review to the place in `Report_74F1492C.pdf` where you can check it. "p" means PDF page and "l" means the grey line number in the margin. Derived numbers show the sum used.

## Summary

- **Research question:** p1 l016-017. "We test whether a second dense encoder complements enc_a while keeping ASR outputs and document return budget fixed, without generating query text."
- **33/33 tests pass, clip correct:** p1 end of §2.1 and Table 4 (p9). Every process ends with "Concord returned to its place amidst the tents"; all 30 timed generations have 13 tokens.
- **3.65 times as long as PyTorch:** Table 1 (p2). 1765.1 / 483.2 = 3.653.
- **Linear = 86.5% of profiled time:** p2 l072. Checked with Table 6: 1464.2 / 1692.7 (sum of the All-CUDA column) = 0.865.
- **E5 and RRF setup:** §3.1 (p2-3), Eq. 1. Weights 0.5/0.5, c = 60, depth D = 1000, Top100 returned, Top5 sent to the generator (p3 l108-111).
- **PyTorch-path transcripts:** p3 l135-136 ("GLM-ASR-Nano's PyTorch reference path (cuda_groups=none)"). Also Appendix C.2, "Transcript provenance".
- **Dev R@5 37.95 to 43.79; 3.39 times the time:** Table 2 (p4) and p1 l022-024. Time ratio: 4.527 / 1.334 = 3.394.
- **Practice gain smaller:** Table 3 (p5). Practice +1.76 against dev +5.84.
- **Added Top5 documents came from enc_a ranks 6-19:** p4 l203-208 and Figure 2(b).
- **BM25 helps only on practice:** p5 l245-250. Table 3: practice +1.84 [0.52, 3.35], dev -0.66 [-3.33, 2.02].
- **No clear answer gain:** p6 l282-286. Table 9: EuroLLM +0.60 [-3.67, 4.80], Llama -0.60 [-4.93, 3.60].

## Strengths

1. **E5-only control.**
   - The authors give the purpose themselves on p2 (§3.1): "this control separates the benefit of combining rankings from the benefit of changing the encoder".
   - Table 2, practice R@5: E5 41.38, enc_a 42.13, fusion 43.89.
   - Table 3, fusion minus E5 at R@100: practice +4.60 [2.73, 6.58], dev +3.24 [1.24, 5.54].
   - Grids fixed in advance: p15 l762-763 ("Both grids were fixed before we inspected the sweep results").
   - Caveat, which is why the review says "reasonably" and leans on R@100: on dev, fusion minus E5 at R@5 is +3.50 [-0.91, 7.74], and that interval includes zero.
2. **Rank analysis.**
   - p4 l203-212 and Figure 2.
   - Two routes at rank 20: 0.5/80 + 0.5/80 = 1/80 = 0.0125.
   - Best possible single-route score: 0.5/61 = 0.0082.
   - Motivation from the HyDE pilot (recovering documents outside the Top100): p2 l091-096.
   - Related: p6 l287-289. None of the 16 pairs recovered from beyond the Top100 reaches the generator (their fused ranks are 26-88).
3. **Open reporting.**
   - BM25 split difference: p5 l245-254, Tables 3 and 11.
   - "also inconclusive": p6 l284-286.
   - "Agreement with human ratings has not been calibrated": p6 l280.
   - Table 3 note: "no correction for multiple comparisons or configuration selection".
   - Second judge: the generator is EuroLLM-22B (p6 l273). The course default judge is also EuroLLM, because `ELM_JUDGE_MODEL` falls back to `ELM_MODEL` in `rag/.env.example`. So adding Llama was the authors' own choice.
4. **Timing boundaries.**
   - ASR: p2 l056-060 (alternating none/all over three process pairs, sync around model.generate, loading excluded).
   - Retrieval: p3 l148-153 (fresh processes, shuffled order, fixed thread counts).
   - Offline build kept separate: p4 l196-199.
   - Table 6 note: "Independent medians are not additive".
   - The brief, `docs/01_submission_requirements.pdf` p1, says: "State what each timing includes, such as model loading, ASR, retrieval or API calls."

## Weaknesses

1. **Split dependence.**
   - Table 3, fusion minus enc_a: practice R@5 +1.76 [-0.42, 3.98] and R@100 +1.69 [-0.29, 3.68]; dev +5.84 [1.52, 10.36] and +3.40 [0.61, 6.66].
   - The R@5 intervals overlap on [1.52, 3.98], so the splits do not conflict. That is why the review calls this framing, not an error.
   - Dev-only quotes: Introduction p1 l022-024 and Conclusion p6 l293-295. Neither gives the practice figure.
   - "dev supported validation, configuration selection, and diagnosis": p3 l137-138.
   - Extra point, not in the review: in Table 10, dev R@5 jumps from 39.11 to 42.65 between w_e 0.25 and 0.40, while practice stays flat (44.22 to 44.17). This suggests the 125-query dev metric is noisy.
2. **Answer test noise.**
   - Table 9 interval widths: 8.47 and 8.53 for fusion minus enc_a. All six widths are 7.6 to 9.2.
   - Table 8 gaps on the same answers (Llama minus EuroLLM): 24.27, 23.07 and 20.93. That is why the review says "more than 20 points".
   - One answer and one rating per request: p6 l278-279.
   - The course offers `--repeats` for repeated judging (`rag/README.md` line 172).
3. **Cost framing.**
   - Table 2 dev: 1.334 s / 125 = 10.7 ms and 4.527 s / 125 = 36.2 ms. The difference is 25.5 ms per query.
   - Practice: 9.7 ms and 31.8 ms (difference 22.2 ms).
   - Ratios as reported: p4 l193-194.
   - ASR is 483.2 ms for the 3.50 s clip (Table 1, on the GPU).
   - The Conclusion (p6 l293-305) has no statement about cost.
   - Single versus batched query encoding is not stated in §3.2 or Appendix C.2. Appendix C.2 only says timing "includes every query".
4. **ASR bottleneck analysis.**
   - Table 5, cuBLAS / custom: 14942/3545 = 4.21; 16958/3339 = 5.08; 13714/3138 = 4.37 (the multi-row shapes). The single-row shape is 381/107 = 3.56.
   - §2.2 (p2 l078-085) explains only the single-row case and gives no reason for the multi-row gap.
   - Vocabulary projection share: 13 x 2.266 ms = 29.5 ms, which is 2.0% of 1464.2 ms.
   - The "13 calls" figure is an inference, hence "presumably" in the review. The basis:
     - 13 tokens per generation (§2.1)
     - 13 softmax and 13 embedding calls per generation (Table 6)
     - the vocabulary softmax runs on a 1 x 59264 row (Table 7)
   - Even at cuBLAS speed for that shape (about 0.64 ms per call), the saving would be about 21 ms out of 1765 ms.

## Detailed comments

1. **Stratified answer analysis.**
   - No new API calls are needed. The rankings, qrels, stored answers and the authors' bootstrap code already exist.
   - Figure 2(a) shows 28 relevant pairs gained and 7 lost at Top5.
   - 375 answers = 3 configurations x 125 queries. They come from 360 unique payloads (p12 l600-601), so most queries' Top5 changed in some way. This is why the "unchanged" group is a useful noise floor.
2. **enc_a with k = 10 as a reference point.**
   - Figure 2(b) bars: rank 6 = 4, 7 = 7, 8 = 4, 9 = 4, 10 = 2. That makes 21 from ranks 6-10, and 7 from ranks 11-19 (28 in total).
   - Table 2 dev: enc_a R@10 = 47.46, fusion R@5 = 43.79 (and fusion R@10 = 53.92).
   - Extra memory: 1003.0 - 550.1 = 452.9 MiB.
   - The context budget was fixed on purpose: p1 l017 ("keeping ... document return budget fixed").

## Deliberately not criticised

- EuroLLM-22B as both generator and judge: this is the course default.
- A personal RTX 5070 Ti under WSL2: no course rule requires the cluster GPUs, and the authors say the GPU is shared (Appendix B.1).
- PyTorch-path transcripts in the RAG experiments: a sound control that keeps ASR fixed.
- No supplementary code: code is optional (`docs/01` p2).
- Guide answers placed in Appendix A: left out at your request.

## Before you submit

- Read the report yourself and check each point against this sheet. Reword anything that doesn't sound like you.
- Check the course's AI-use rules for the individual review, and declare this help if they require it.
