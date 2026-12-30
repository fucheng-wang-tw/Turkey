"""Recent chat messages, kept in memory only, and the prompt text built from them."""

import asyncio
import io
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional, Set, Tuple

from linebot.v3.messaging import AsyncMessagingApi, AsyncMessagingApiBlob
from linebot.v3.webhooks import MessageEvent, UnsendEvent
from PIL import Image, ImageOps

from .config import settings

logger = logging.getLogger(__name__)

BOT_NAME = "火雞（你）"
# Older messages are cut to this many characters; the one being answered is not
MAX_TEXT_LENGTH = 1000
MAX_QUOTE_LENGTH = 50
PROFILE_TIMEOUT = 2
IMAGE_TIMEOUT = 8

# What to show for messages that are not text
PLACEHOLDERS = {
    "image": "[圖片]",
    "sticker": "[貼圖]",
    "video": "[影片]",
    "audio": "[語音]",
    "file": "[檔案]",
    "location": "[位置資訊]",
}


@dataclass
class ChatMessage:
    """One message, or several images that one person sent in a row."""

    ids: List[str]
    timestamp: float
    kind: str
    text: str
    user_id: Optional[str] = None
    is_bot: bool = False
    quoted_id: Optional[str] = None
    unsent_ids: Set[str] = field(default_factory=set)
    # Bot replies only: the numbers of the images it saw when it wrote this
    seen_images: List[int] = field(default_factory=list)
    # Images only: the number of the first one, and message ID -> place in its album
    first_number: int = 0
    album_id: Optional[str] = None
    album_places: Dict[str, int] = field(default_factory=dict)
    # Message ID -> shrunk JPEG, for images that were already downloaded
    images: Dict[str, bytes] = field(default_factory=dict)

    def number(self, image_id: str) -> int:
        """The number of an image in its chat. It stays the same in every prompt."""
        return self.first_number + self.ids.index(image_id)


CHATS: Dict[str, Deque[ChatMessage]] = defaultdict(
    lambda: deque(maxlen=settings.CONTEXT_MAX_MESSAGES)
)
# Conversation ID -> how many images it has had
IMAGE_COUNTS: Dict[str, int] = defaultdict(int)
# (conversation ID, user ID) -> display name
NAMES: Dict[Tuple[str, str], str] = {}


def get_conversation_id(event) -> str:
    """
    Determine the unique ID for the conversation.
    Uses group/room ID if available, otherwise user ID.
    """
    if event.source.type == "group":
        return event.source.group_id
    elif event.source.type == "room":
        return event.source.room_id
    else:
        return event.source.user_id


def _add_image(message: ChatMessage, image_id: str, album) -> None:
    """Add an image to a message, in album order: LINE may deliver them out of order."""
    position = len(message.ids)
    if album and album.id == message.album_id:
        while position and message.album_places.get(message.ids[position - 1], 0) > album.index:
            position -= 1
    elif album:
        message.album_places.clear()  # a new album goes after the earlier images
    message.album_id = album.id if album else None
    if album:
        message.album_places[image_id] = album.index
    message.ids.insert(position, image_id)


def record_message(event: MessageEvent) -> Optional[Tuple[ChatMessage, List[ChatMessage]]]:
    """
    Remember an incoming message.
    Returns it with the messages before it, or None if there is nothing new to handle.
    """
    kind = event.message.type
    if kind != "text" and kind not in PLACEHOLDERS:
        return None

    conversation_id = get_conversation_id(event)
    chat = CHATS[conversation_id]
    if any(event.message.id in m.ids for m in chat):
        logger.debug(f"Ignored a repeated webhook for message {event.message.id}")
        return None

    before = list(chat)
    message = ChatMessage(
        ids=[event.message.id],
        timestamp=event.timestamp / 1000,
        kind=kind,
        text=event.message.text if kind == "text" else PLACEHOLDERS[kind],
        user_id=event.source.user_id,
        quoted_id=getattr(event.message, "quoted_message_id", None),
    )

    # A shared album arrives as one event per photo: keep it as one message so
    # that it doesn't push the conversation out
    last = before[-1] if before else None
    album = getattr(event.message, "image_set", None)
    if kind == "image":
        IMAGE_COUNTS[conversation_id] += 1
        message.first_number = IMAGE_COUNTS[conversation_id]
    if kind == "image" and last and last.kind == "image" and last.user_id == message.user_id:
        _add_image(last, message.ids[0], album)
        last.timestamp = message.timestamp
    else:
        if album:
            message.album_places[message.ids[0]] = album.index
            message.album_id = album.id
        chat.append(message)
    logger.debug(
        f"[{conversation_id}] <- {message.text} "
        f"(type={kind} id={event.message.id} user={message.user_id} "
        f"quoted={message.quoted_id} stored={len(chat)}"
        f"{f' album={album.index}/{album.total}' if album else ''})"
    )
    return message, before


def record_reply(conversation_id: str, message_ids: List[str], text: str, seen_images: List[int]) -> None:
    """Remember what the bot answered, and which images it was looking at."""
    CHATS[conversation_id].append(
        ChatMessage(ids=message_ids, timestamp=time.time(), kind="text", text=text,
                    is_bot=True, seen_images=seen_images)
    )


def record_unsend(event: UnsendEvent) -> None:
    """Mark a message as unsent. It stays in the context with a note."""
    conversation_id = get_conversation_id(event)
    found = False
    for message in CHATS[conversation_id]:
        if event.unsend.message_id in message.ids:
            message.unsent_ids.add(event.unsend.message_id)
            found = True
    logger.debug(f"[{conversation_id}] unsent {event.unsend.message_id} (in context: {found})")


async def _fetch_name(source, conversation_id: str, user_id: str, api: AsyncMessagingApi) -> None:
    """Look up a display name once. On failure it is tried again next time."""
    if (conversation_id, user_id) in NAMES:
        return
    try:
        async with asyncio.timeout(PROFILE_TIMEOUT):
            if source.type == "group":
                profile = await api.get_group_member_profile(conversation_id, user_id)
            elif source.type == "room":
                profile = await api.get_room_member_profile(conversation_id, user_id)
            else:
                profile = await api.get_profile(user_id)
        NAMES[conversation_id, user_id] = " ".join(profile.display_name.split())
        logger.debug(f"Display name of {user_id}: {NAMES[conversation_id, user_id]}")
    except Exception as e:
        logger.warning(f"Could not get a display name: {type(e).__name__} {getattr(e, 'status', '')}")


def _recent(message: ChatMessage, before: List[ChatMessage]) -> List[ChatMessage]:
    """The earlier messages that are new enough to be part of the context."""
    oldest = message.timestamp - settings.CONTEXT_MAX_MINUTES * 60
    return [m for m in before if m.timestamp >= oldest]


def _shrink(data: bytes) -> bytes:
    """Turn an image upright, shrink it and convert it to JPEG."""
    with Image.open(io.BytesIO(data)) as image:
        original = image.size
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((settings.CONTEXT_IMAGE_SIZE, settings.CONTEXT_IMAGE_SIZE))
        output = io.BytesIO()
        image.save(output, "JPEG", quality=85)
    width, height = image.size
    logger.debug(
        f"Image {original[0]}x{original[1]} ({len(data) // 1024} KB) -> {width}x{height} "
        f"({output.tell() // 1024} KB), about {-(-width // 28) * -(-height // 28)} tokens"
    )
    return output.getvalue()


async def _load_image(holder: ChatMessage, message_id: str, api: AsyncMessagingApiBlob) -> None:
    """Download an image once and keep it with its message."""
    if message_id in holder.images:
        logger.debug(f"Image {message_id} was already downloaded")
        return
    started = time.perf_counter()
    try:
        async with asyncio.timeout(IMAGE_TIMEOUT):
            data = await api.get_message_content(message_id)
        holder.images[message_id] = await asyncio.to_thread(_shrink, bytes(data))
        logger.debug(f"Image {message_id} ready in {time.perf_counter() - started:.2f}s")
    except Exception as e:
        logger.warning(f"Could not read image {message_id}: {type(e).__name__} {getattr(e, 'status', '')}")


async def load_images(message: ChatMessage, before: List[ChatMessage],
                      api: AsyncMessagingApiBlob) -> Dict[int, bytes]:
    """
    The images to show the LLM, oldest first, by image number.
    A quoted image comes first, then the newest ones. Unsent images are skipped.
    """
    recent = _recent(message, before)
    holders = {
        i: m for m in before if m.kind == "image" and (m in recent or message.quoted_id in m.ids)
        for i in m.ids if i not in m.unsent_ids and (m in recent or i == message.quoted_id)
    }
    # Stable sort: the quoted one first, the rest stay newest first
    chosen = sorted(reversed(holders), key=lambda i: i != message.quoted_id)[:settings.CONTEXT_MAX_IMAGES]
    if holders:
        logger.debug(f"Images in context: {len(holders)}, using {chosen}")
    await asyncio.gather(*(_load_image(holders[i], i, api) for i in chosen))
    return {m.number(i): m.images[i] for i, m in holders.items() if i in chosen and i in m.images}


def _image_text(message: ChatMessage, attached: List[int], image_id: Optional[str] = None) -> str:
    """An image, or all images of a message, and whether the LLM gets them this time."""
    ids = [image_id] if image_id else message.ids
    numbers = [message.number(i) for i in ids]
    shown = [f"[圖片{n}]" for n in numbers if n in attached]
    if len(numbers) == 1:
        return shown[0] if shown else f"[圖片{numbers[0]}]（這次沒附上）"
    text = f"[圖片{numbers[0]}]～[圖片{numbers[-1]}] 共 {len(numbers)} 張"
    if len(shown) == len(numbers):
        return text
    return f"{text}（這次" + (f"只附上 {' '.join(shown)}）" if shown else "都沒附上）")


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…（後面省略）"


def _format(message: ChatMessage, names: Dict[Optional[str], str],
            by_id: Dict[str, ChatMessage], attached: List[int], limit: Optional[int]) -> str:
    """One message as a "14:05 name：text" line."""
    text = _image_text(message, attached) if message.kind == "image" else message.text
    if limit is not None:
        text = _shorten(text, limit)
    # Indent extra lines so that they can't pass for someone else's message
    text = "\n    ".join(text.splitlines())

    notes = ""
    quoted = by_id.get(message.quoted_id)
    if quoted:
        quote = _shorten(" ".join(quoted.text.split()), MAX_QUOTE_LENGTH)
        if quoted.kind == "image":
            quote = _image_text(quoted, attached, message.quoted_id)
        notes += f"（回覆 {BOT_NAME if quoted.is_bot else names[quoted.user_id]}：「{quote}」）"
    if message.seen_images:
        notes += f"（當時看的是 {' '.join(f'[圖片{n}]' for n in message.seen_images)}）"
    if message.unsent_ids:
        some = len(message.unsent_ids) < len(message.ids)
        notes += f"（已收回其中 {len(message.unsent_ids)} 張）" if some else "（已收回）"

    name = BOT_NAME if message.is_bot else names[message.user_id]
    clock = datetime.fromtimestamp(message.timestamp).strftime("%H:%M")
    return f"{clock} {name}{notes}：{text}"


async def build_prompt(event: MessageEvent, message: ChatMessage,
                       before: List[ChatMessage], attached: List[int],
                       api: AsyncMessagingApi, called: bool = True) -> str:
    """
    The recent conversation, followed by the message to answer.
    `attached` are the numbers of the images that go with it. `called` is False when
    the bot joins in by itself.
    """
    recent = _recent(message, before)
    # A quoted message is shown even when it is too old to be listed itself
    by_id = {i: m for m in before for i in m.ids}
    quoted = [by_id[m.quoted_id] for m in [*recent, message] if m.quoted_id in by_id]

    conversation_id = get_conversation_id(event)
    # dict.fromkeys: unique, in order of appearance
    users = list(dict.fromkeys(m.user_id for m in [*recent, message, *quoted] if not m.is_bot))
    await asyncio.gather(*(_fetch_name(event.source, conversation_id, u, api) for u in users if u))
    names = {u: NAMES.get((conversation_id, u), f"成員{i}") for i, u in enumerate(users, 1)}

    lines = []
    if recent:
        lines += ["[最近的聊天紀錄]", *(_format(m, names, by_id, attached, MAX_TEXT_LENGTH) for m in recent), ""]
    lines += ["[現在叫你的訊息]" if called else "[最新的訊息]", _format(message, names, by_id, attached, None)]
    if not called:
        lines += ["", settings.INTERJECT_PROMPT.rstrip()]
    prompt = "\n".join(lines)
    logger.debug(
        f"[{conversation_id}] context: {len(recent)} messages used, "
        f"{len(before) - len(recent)} too old, {len(prompt)} characters\n"
        f"----- prompt -----\n{prompt}\n----- end of prompt -----"
    )
    return prompt
