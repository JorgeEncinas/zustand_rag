@app.post("/api/chat/stream")
async def chat_stream_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    async def event_generator():
        t_start = time.perf_counter()
        t_rerank = t_start # Guard against UnboundLocalError, maybe rerank_node branch never enters (which would be unexpected).
        first_token_seen = False

        # Stream events from LangGraph execution
        async for event in rag_app.astream_events({"query": request.query}, version="v2"):
            kind = event["event"]

            # When rerank_node completes, send the retrieved citations to the client IMMEDIATELY
            if kind == "on_chain_end" and event["name"] == "rerank_node":
                t_rerank = time.perf_counter()
                print(f"[TIMING] Retrieval + Reranking done in: {t_rerank - t_start:.2f}s")

                output = event.get("data", {}).get("output", {})
                citations = output.get("reranked_chunks", [])

                citation_payload = [
                    {
                        "citation_index": i + 1,
                        "source_file": chnk.get("source_file", ""),
                        "header": chnk.get("header", ""),
                        "preview": chnk.get("content", "").strip()[:200]
                    }
                    for i, chnk in enumerate(citations)
                ]
                yield f"event: citations\ndata: {json.dumps(citation_payload)}\n\n"

            # When the LLM streams tokens inside generate_node
            elif kind == "on_chat_model_stream":
                if not first_token_seen:
                    first_token_seen = True
                    t_first_token = time.perf_counter()
                    print(f"[TIMING] TTFT (Time to First Token from start): {t_first_token - t_start:.2f}s")
                    print(f"[TIMING] LLM latency before first token: {t_first_token - t_rerank:.2f}s")
                
                chunk = event["data"]["chunk"]
                raw_content = chunk.content

                token_text = ""
                if isinstance(raw_content, str):
                    token_text = raw_content
                elif isinstance(raw_content, list):
                    for part in raw_content:
                        if isinstance(part, dict):
                            # Only take actual user-facing text, ignore thoughts and signatures
                            if part.get("type") == "text" and "text" in part:
                                token_text += part["text"]
                        elif isinstance(part, str):
                            token_text += part

                if token_text:
                    yield f"event: token\ndata: {json.dumps({'token': token_text})}\n\n"

        print(f"[STREAM] DONE | Total pipeline duration: {time.perf_counter() - t_start:.2f}s")
        yield "event: done\ndata: {}\n\n"
        

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no" #Disables proxy & client-side packet buffering
        }
    )