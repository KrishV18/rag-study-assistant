import store


def _parse_chunk_id(chunk_id: str) -> tuple[str, int, str, int]:
    """Parse deterministic ID '<file>::p<page>::<type>::<chunk_index>'."""
    file_name, page_part, chunk_type, index_part = chunk_id.rsplit("::", 3)
    if not page_part.startswith("p"):
        raise ValueError(f"Unexpected page segment in chunk id: {chunk_id!r}")
    return file_name, int(page_part[1:]), chunk_type, int(index_part)


def _fetch_page_chunks_by_where(
    collection,
    file_name: str,
    page_num: int,
    chunk_type: str,
    cache: dict[tuple[str, int, str], list[dict]],
) -> list[dict]:
    """Fetch all chunks for (file, page, type) via metadata filter, sorted by chunk_index."""
    key = (file_name, page_num, chunk_type)
    if key not in cache:
        raw = collection.get(
            where={"$and": [{"file": file_name}, {"page": page_num}, {"type": chunk_type}]},
            include=["documents", "metadatas"],
        )
        items: list[dict] = []
        for cid, doc_text, meta in zip(
            raw.get("ids") or [],
            raw.get("documents") or [],
            raw.get("metadatas") or [],
        ):
            items.append(
                {
                    "id": cid,
                    "text": doc_text,
                    "file": meta["file"],
                    "page": meta["page"],
                    "type": meta["type"],
                    "chunk_index": meta["chunk_index"],
                }
            )
        items.sort(key=lambda item: item["chunk_index"])
        cache[key] = items
    return cache[key]


def expand_context(
    hits: list[dict],
    collection_name: str,
    window: int = 1,
    max_chars: int = 6000,
) -> list[dict]:
    """Expand retrieved hits with adjacent chunks on the same/neighboring pages.

    For each hit (in ranked order), fetches same-page neighbors within `chunk_index +- window`
    by deterministic ID. If the hit is chunk 0 of its page, also fetches the last text chunk
    of the previous page; if it is the last chunk of its page, also fetches chunk 0 of the
    next page via metadata `where`. Results preserve reading order within each hit's
    neighborhood, deduplicated and marked `is_hit`/`from_neighbor`. All core hits are
    reserved first before spending the remaining `max_chars` budget on neighbors in
    hit-rank order, so higher-ranked neighbors never evict lower-ranked or guard hits.
    """
    if not hits or max_chars <= 0:
        return []

    core_hits: list[dict] = []
    seen_core_ids: set[str] = set()
    for hit in hits:
        cid = hit["id"]
        if cid not in seen_core_ids:
            seen_core_ids.add(cid)
            core_hits.append(hit)

    core_rank_by_id = {hit["id"]: idx for idx, hit in enumerate(core_hits)}

    client = store._get_client()
    collection = client.get_collection(name=collection_name, embedding_function=None)
    seen_ids: set[str] = set()
    page_cache: dict[tuple[str, int, str], list[dict]] = {}

    entries: list[dict] = []

    for rank_idx, hit in enumerate(core_hits):
        file_name, page_num, chunk_type, chunk_index = _parse_chunk_id(hit["id"])
        group: list[dict] = []

        if window > 0:
            # 1. Previous page tail if hit is chunk 0 of a non-figure page.
            if chunk_type != "figure" and chunk_index == 0 and page_num > 1:
                prev_chunks = _fetch_page_chunks_by_where(
                    collection, file_name, page_num - 1, "text", page_cache
                )
                if prev_chunks:
                    group.append(prev_chunks[-1])

            # 2. Same-page window [chunk_index - window, ..., chunk_index + window] by ID.
            start_idx = max(0, chunk_index - window)
            window_ids = [
                f"{file_name}::p{page_num}::{chunk_type}::{idx}"
                for idx in range(start_idx, chunk_index + window + 1)
            ]
            raw_win = collection.get(ids=window_ids, include=["documents", "metadatas"])
            by_id = {
                cid: {
                    "id": cid,
                    "text": doc_text,
                    "file": meta["file"],
                    "page": meta["page"],
                    "type": meta["type"],
                    "chunk_index": meta["chunk_index"],
                }
                for cid, doc_text, meta in zip(
                    raw_win.get("ids") or [],
                    raw_win.get("documents") or [],
                    raw_win.get("metadatas") or [],
                )
            }
            for cid in window_ids:
                if cid == hit["id"]:
                    group.append(dict(hit, chunk_index=chunk_index))
                elif cid in by_id:
                    group.append(by_id[cid])

            # 3. Next page chunk 0 if hit is the last chunk of its page.
            if chunk_type != "figure":
                next_same_page_id = f"{file_name}::p{page_num}::{chunk_type}::{chunk_index + 1}"
                if next_same_page_id not in by_id:
                    same_page_chunks = _fetch_page_chunks_by_where(
                        collection, file_name, page_num, chunk_type, page_cache
                    )
                    if not same_page_chunks or chunk_index >= same_page_chunks[-1]["chunk_index"]:
                        raw_next = collection.get(
                            where={
                                "$and": [
                                    {"file": file_name},
                                    {"page": page_num + 1},
                                    {"type": "text"},
                                    {"chunk_index": 0},
                                ]
                            },
                            include=["documents", "metadatas"],
                        )
                        next_ids = raw_next.get("ids") or []
                        if next_ids:
                            meta = (raw_next.get("metadatas") or [])[0]
                            doc_text = (raw_next.get("documents") or [])[0]
                            group.append(
                                {
                                    "id": next_ids[0],
                                    "text": doc_text,
                                    "file": meta["file"],
                                    "page": meta["page"],
                                    "type": meta["type"],
                                    "chunk_index": meta["chunk_index"],
                                }
                            )
        else:
            group.append(dict(hit, chunk_index=chunk_index))

        for pos_in_group, chunk in enumerate(group):
            cid = chunk["id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)

            is_hit = cid in seen_core_ids
            marked = dict(chunk)
            if is_hit and cid != hit["id"]:
                matched_hit = core_hits[core_rank_by_id[cid]]
                marked.update(matched_hit)
            marked["is_hit"] = is_hit
            marked["from_neighbor"] = not is_hit

            entries.append(
                {
                    "chunk": marked,
                    "is_hit": is_hit,
                    "core_rank": core_rank_by_id[cid] if is_hit else None,
                    "neighbor_rank": (rank_idx, pos_in_group) if not is_hit else None,
                    "keep": False,
                }
            )

    core_indices = sorted(
        (i for i, e in enumerate(entries) if e["is_hit"]),
        key=lambda i: entries[i]["core_rank"],
    )
    core_chars = sum(len(entries[i]["chunk"]["text"]) for i in core_indices)

    if core_chars <= max_chars:
        for i in core_indices:
            entries[i]["keep"] = True
        remaining = max_chars - core_chars
        neighbor_indices = sorted(
            (i for i, e in enumerate(entries) if not e["is_hit"]),
            key=lambda i: entries[i]["neighbor_rank"],
        )
        for i in neighbor_indices:
            nlen = len(entries[i]["chunk"]["text"])
            if nlen <= remaining:
                entries[i]["keep"] = True
                remaining -= nlen
    else:
        # Core hits alone exceed max_chars: reserve in hit-rank order, no neighbors added.
        used = 0
        for i in core_indices:
            hlen = len(entries[i]["chunk"]["text"])
            if used + hlen <= max_chars:
                entries[i]["keep"] = True
                used += hlen
        if used == 0 and core_indices:
            first_i = core_indices[0]
            entries[first_i]["keep"] = True
            entries[first_i]["chunk"]["text"] = entries[first_i]["chunk"]["text"][:max_chars]

    return [e["chunk"] for e in entries if e["keep"]]

