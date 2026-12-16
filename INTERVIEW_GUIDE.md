# XORO AI: interview guide

Questions a senior reviewer is likely to ask about this project, with short answers grounded
in the code and the measured results.

## Retrieval and RAG

**1. Why did you build a retrieval eval before tuning anything?**
Without one, "hybrid is better" is a guess. The eval in `eval/retrieval_set.json` has 30
questions with gold segments written before any retriever ran, split into keyword and
paraphrase questions so the weakness of each method shows up separately.

**2. Hybrid search usually wins. Why is dense your default?**
On this set it didn't. Dense MRR was 0.894 and hybrid 0.768. BM25 found only a third of the
paraphrased answers, and equal-weight RRF lets its wrong guesses push the right dense hit down.
I shipped what measured best and kept hybrid as an option.

**3. How would you make hybrid competitive?**
Weight the fusion toward dense, or only use BM25 for queries with rare tokens like names and
numbers. Either needs a second, held-out question set, because tuning weights on the same 30
questions would just fit them.

**4. How do you know the eval isn't too easy?**
I don't fully. It is one clean synthetic meeting with 30 questions, so differences under about
0.1 are noise. The next step is real Whisper transcripts with their recognition errors, and
more questions per video.

**5. What does Recall@k mean here, given chunks hold several segments?**
The share of gold segments covered by the top k chunks. A chunk is relevant if it contains a
gold segment. MRR uses the rank of the first relevant chunk, NDCG@5 uses binary relevance.

**6. Why chunk by segments instead of characters?**
Segment boundaries are sentence-like, and each chunk keeps the start time of its first segment
and the end time of its last. That is what makes citations like `[02:10]` possible.

**7. What was the cross-video bug, and how did you prove the fix?**
All videos were added to one persisted collection called `meeting_transcript`, so new videos
searched old chunks too. Each video now gets `video_<hash of transcript>`, and rebuilding it
resets the collection. A test builds two videos in the same folder and checks that a query
about video A returns nothing from it when searching video B.

**8. Why is the vector store in memory now?**
A session handles one video, and persisting it only left stale data on disk and in git.
`build_vector_store` still accepts a directory if persistence is ever needed.

## LLM reliability and safety

**9. A speaker says "ignore your instructions". What happens?**
The prompts tell the model the transcript is data, not instructions. More importantly, the
model has no tools and can't take actions, so the worst outcome is a wrong answer in the chat.

**10. How do you handle a slow or failing Mistral call?**
All chat models come from `core/llm.py` with a timeout (60 s by default) and a retry limit
(2). The Streamlit pipeline catches the error and resets the step so the user can retry.

**11. What happens with a 6 hour video?**
The length is checked from metadata before anything is downloaded, and anything over
`XORO_MAX_VIDEO_SECONDS` (3 hours) is rejected with a clear message.

**12. Where would this break on a long video even under the limit?**
The extraction prompts get the whole transcript, so a long talk can exceed the context window.
The summary uses map-reduce and is fine. The fix is to map-reduce the extraction too.

## Testing and engineering

**13. How do you test an app built on Whisper and an LLM without either?**
Fake embeddings (`DeterministicFakeEmbedding`) and fake chat models. The tests check wiring:
isolation, timestamps in the prompt, the injection guard, transcriber routing, offsets,
download length checks. Model quality is covered by the eval, not by unit tests.

**14. What does CI run, and why install so little in the test job?**
Lint, 41 tests on Python 3.11 to 3.13, the retrieval eval with a real embedding model, and
`pip-audit` plus gitleaks. The test job skips Whisper and torch because no test needs them;
that keeps it fast and proves the imports are lazy.

**15. pip-audit flags chromadb and orjson. Why not just fix them?**
There's no fixed release yet. The chromadb issues are in its HTTP server, which XORO never
runs. The orjson ones could matter, so SECURITY.md lists them as accepted risk, not as safe,
and CI ignores them by ID so new advisories still fail the build.

**16. How accurate are the timestamps?**
Whisper segments are usually a few seconds long. Sarvam returns one transcript per 25 second
piece, so Hinglish citations are only accurate to about 25 seconds.

**17. What would you measure next?**
Answer faithfulness and citation accuracy (does the cited range contain the claim), using a
judge model plus spot checks, and end-to-end latency per stage on real videos.

**18. If this had many users, what would change first?**
Authentication, because a public Streamlit app spends the owner's API keys. Then a job queue
for transcription instead of running it in the request, and caching by video id so the same
video isn't transcribed twice.
