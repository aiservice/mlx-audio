#!/usr/bin/env python3
"""Minimal Python port of CmsUtils.getBookById."""

from __future__ import annotations

from typing import Any

import requests

HOST = "http://admin.moujishu.com"
API = HOST + "/rest/api"
UPLOAD_PWD = "wylovelqlovewhy"

GET_BOOK = API + "/getBook"


def get_book_by_id(book_id: str) -> dict[str, Any] | None:
    response = requests.post(
        GET_BOOK,
        params={"pwd": UPLOAD_PWD},
        data={"bookId": str(book_id)},
        timeout=30,
    )
    response.raise_for_status()

    payload = response.json()
    if payload.get("code") not in (0, None):
        return None

    data = payload.get("data")
    return data if isinstance(data, dict) and data else None
