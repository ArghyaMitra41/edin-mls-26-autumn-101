# Individual review: Report_74F1492C

Paste each field into the matching Learn box. The text under each heading is plain text, so it pastes cleanly. Word counts are simple whitespace counts (total 1014 / 1050).

## Summary (145 / 150 words)

For ASR, the authors complete the four required CUDA kernel groups. All 33 supplied tests pass and the test clip is transcribed correctly, but on an RTX 5070 Ti the all-CUDA path takes 3.65 times as long as PyTorch, with linear layers using 86.5% of profiled time. For RAG, they ask whether a second local encoder can complement the supplied enc_a without generating new query text. They index the corpus with e5-base-v2 and merge the two rankings with equal-weight reciprocal rank fusion, keeping the transcripts (from the PyTorch ASR path) and the five-document context fixed. On dev, fusion raises Recall@5 from 37.95% to 43.79% at 3.39 times the CPU retrieval time; the practice gain is smaller. The relevant documents it adds to the Top5 were already ranked 6-19 by enc_a. Adding BM25 helps only on practice, and neither LLM judge finds a clear answer-quality gain.

## Strengths (294 / 300 words)

1. The controls isolate what fusion adds. The E5-only run (Tables 2-3) checks whether E5 is simply a better encoder. On practice, E5 alone is worse than enc_a at Recall@5 (41.38% vs 42.13%), yet fusion beats both, and fusion beats E5 at Recall@100 on both splits with intervals above zero. With fixed transcripts, paired bootstrap intervals and a weight grid set in advance (Appendix C.4), the gain can reasonably be credited to combining rankings, not to E5 alone.

2. The rank analysis (Section 3.4, Figure 2) explains how the gain arises. All 28 relevant documents fusion adds to the dev Top5 were already ranked 6-19 by enc_a, and the RRF arithmetic shows why: a document ranked 20th by both encoders scores 1/80 = 0.0125, above the 0.0082 maximum for a document found by one route. This changes how the result should be read. Fusion mostly promotes enc_a's near misses instead of adding the new evidence that motivated the work (Section 3.1).

3. Negative and uncertain results are reported openly. BM25's practice gain is shown not to hold on dev (Tables 3, 11), the answer results are called inconclusive under both judges, and limits are stated plainly, such as intervals not corrected for selection and judges not checked against human ratings. Adding Llama-3.3-70B as a second judge was a sensible check, since EuroLLM also wrote the answers. This makes the retrieval results easier to trust.

4. Timings have clear boundaries. ASR timing wraps model.generate with GPU synchronisation, excludes loading and alternates PyTorch and CUDA runs (Section 2.2). Retrieval costs come from fresh processes in shuffled order, and the one-off 135.84 s E5 index build is kept apart from per-query cost (Section 3.3). This is what the brief asks for and makes the cost ratios believable.

## Weaknesses (292 / 300 words)

1. The size of the main gain depends on the split. Fusion adds 5.84 Recall@5 points on dev (125 queries) but 1.76 on practice (350 queries), where both recall intervals include zero (Table 3). The intervals overlap, so this is a framing problem, not an error, but the Introduction and Conclusion quote only dev, which may overstate the gain. Section 3.2 also says dev supported "configuration selection", so it may not be a clean held-out test.

2. The answer test cannot tell "no effect" from "too noisy to see". Each query gets one answer and one rating per judge, and the fusion-versus-enc_a intervals in Table 9 are about 8.5 points wide. The judges also differ by more than 20 points on the same answers (Table 8), and their per-query agreement is not reported. The authors word this carefully, but whether better retrieval gives better answers stays open.

3. Cost appears mainly as ratios and is missing from the Conclusion. The 3.39-times retrieval time sounds large, but from Table 2 it averages about 11 versus 36 ms per dev query. There is no p95 latency, no note on whether queries were encoded singly or in batches, and no comparison with ASR (483 ms for the 3.5 s clip, Table 1) or generation. Without this, readers cannot judge the trade-off.

4. The ASR bottleneck analysis stops early. The tiled GEMM is 4 to 5 times slower than cuBLAS on the multi-row shapes (Table 5), but the report does not say why, though linear layers take 86.5% of profiled time. The only shape singled out for a new kernel, the single-row vocabulary projection, matters little: at 2.27 ms per call, presumably once per token (13 tokens, Section 2.1), it is about 2% of linear time.

## Detailed Comments (283 / 300 words)

1. My main suggestion is to test whether the Recall@5 gain reaches the answers. You can start this without new API calls. Split the 125 dev queries by what fusion did to the relevant documents in the Top5 (gained at least one, lost at least one, or unchanged), and report the paired answer-score difference for each group and judge. If the "gained" group improves and the "lost" group gets worse, the gain does reach the answers and is just diluted in the overall mean. The "unchanged" group gives a noise floor: how much scores move when only the order or the non-relevant documents change. If nothing moves, either the generator ignores the new evidence or the judges cannot see it. Per-query agreement between the two judges (for example a rank correlation) would help tell these apart. If budget allows, repeat generation and judging only for the changed queries, which costs far less than repeating all 375 answers. The groups will be small, so present this as a diagnostic.

2. Figure 2(b) shows that 21 of the 28 relevant documents added to the Top5 were at enc_a ranks 6-10. So a useful reference point is enc_a with k = 10. Its dev Recall@10 (47.46%) is already above fusion's Recall@5 (43.79%), with no second encoder and no extra 450 MiB of memory, but with a prompt twice as long. I understand the context size was fixed on purpose. Still, running this through the same generation and judging, and reporting prompt tokens and per-query latency for both, would show whether fusion is the cheaper way to get these documents to the generator. Longer prompts may also distract the generator, and the same judging would show this.
