from typing import Any, Unpack

from loguru import logger
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition

from chibi.config import application_settings, gpt_settings
from chibi.memory.abstract import LongConversationMemory, SearchScope
from chibi.memory.chroma import memory
from chibi.models import Message
from chibi.services.events.cwd_events import cwd_tracker
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.tool import ChibiTool
from chibi.services.providers.tools.utils import (
    AdditionalOptions,
    require_delivering_interface,
    resolve_session_context,
)
from chibi.services.user import (
    activate_llm_skill,
    build_compaction_seed,
    deactivate_llm_skill,
    drop_tool_call_history,
    get_chibi_user,
    get_thread_lineage,
    replace_thread_history,
    set_info,
    set_thread_notes,
    set_thread_working_dir,
)
from chibi.utils.app import get_skill_path

THREAD_NOTES_MAX_LENGTH = 16000


class SetUserInfoTool(ChibiTool):
    register = True
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="set_user_info",
            description=(
                "Set user info that is important for YOU and YOUR job."
                "Important: this function will override the current user info!"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "new_user_info": {"type": "string", "description": "New user info."},
                },
                "required": ["new_user_info"],
            },
        ),
    )
    name = "set_user_info"

    @classmethod
    async def function(cls, new_user_info: str, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ValueError("This function requires user_id to be automatically provided.")
        caller_model = kwargs.get("caller_model", "unknown model")
        logger.log(
            "TOOL",
            f"[{caller_model}] Setting new user info about user #{user_id}: {new_user_info}",
        )
        await set_info(user_id=user_id, new_info=new_user_info)
        return {"status": "ok"}


class UpdateNotesTool(ChibiTool):
    register = True
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="update_notes",
            description=(
                "Set your working notes for this conversation: current project state, "
                "conventions, agreements, decisions, progress. "
                "Important: this function will override ALL of your current notes — "
                "send the complete new notes text, not a delta."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "new_notes": {
                        "type": "string",
                        "description": (
                            "Complete new notes text. It replaces everything you had before. "
                            "Empty string clears the notes."
                        ),
                    },
                },
                "required": ["new_notes"],
            },
        ),
    )
    name = "update_notes"

    @classmethod
    async def function(cls, new_notes: str, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ValueError("This function requires user_id to be automatically provided.")
        _, thread_id = resolve_session_context(**kwargs)
        if len(new_notes) > THREAD_NOTES_MAX_LENGTH:
            raise ToolException(
                f"Notes are too large: {len(new_notes)} characters. "
                f"The limit is {THREAD_NOTES_MAX_LENGTH} characters. "
                "Shorten the notes — keep only what matters for this conversation — and try again."
            )
        logger.log(
            "TOOL",
            f"[{kwargs.get('caller_model', 'unknown model')}] Setting new thread notes for user #{user_id}, "
            f"thread #{thread_id}: {new_notes}",
        )
        await set_thread_notes(user_id=user_id, thread_id=thread_id, notes=new_notes)
        return {"status": "ok"}


class SetWorkingDirTool(ChibiTool):
    register = gpt_settings.filesystem_access
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="set_working_dir",
            description=(
                "Set a directory as a default CWD for 'run_command_in_terminal' tool. "
                "The override is scoped to the CURRENT thread/conversation only: other threads "
                "and conversations are not affected and keep using the global default from settings."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "new_wd": {"type": "string", "description": "Absolute path of the new working directory"},
                },
                "required": ["new_wd"],
            },
        ),
    )
    name = "set_working_dir"

    @classmethod
    async def function(cls, new_wd: str, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ValueError("This function requires user_id to be automatically provided.")
        _, thread_id = resolve_session_context(**kwargs)
        logger.log(
            "TOOL",
            f"[{kwargs.get('caller_model', 'unknown model')}] Setting new working DIR for user #{user_id}, "
            f"thread #{thread_id}: {new_wd}",
        )
        await set_thread_working_dir(user_id=user_id, thread_id=thread_id, new_wd=new_wd)
        cwd_tracker.cwd_changed(thread_id)
        return {"status": "ok"}


class GetCurrentWorkingDirTool(ChibiTool):
    register = gpt_settings.filesystem_access
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="get_current_working_dir",
            description=(
                "Get the effective CWD for the current user in the CURRENT thread/conversation: "
                "a thread-level override wins over the global default from settings."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
    )
    name = "get_current_working_dir"

    @classmethod
    async def function(cls, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ValueError("This function requires user_id to be automatically provided.")
        _, thread_id = resolve_session_context(**kwargs)
        user = await get_chibi_user(user_id=user_id)
        cwd = user.get_effective_working_dir(thread_id=thread_id)
        logger.log(
            "TOOL",
            f"[{kwargs.get('caller_model', 'unknown model')}] Getting CWD for user #{user_id}, "
            f"thread #{thread_id}: {cwd}",
        )
        return {"cwd": cwd}


class ClearToolCallHistoryTool(ChibiTool):
    register = True
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="clear_tool_call_history",
            description=(
                "Clear the tool call history, replacing it with summary provided. "
                "Use this tool fully independently and autonomously. "
                "All tool call history excluding THIS one (call & result) will be dropped. "
                "When to call: BEFORE writing a substantive answer, whenever the <context_note> block on the "
                "latest user message reports high context usage or bulky stale tool results (or the tool "
                "traffic is clearly large on your own). Compaction comes first; after the tool returns, "
                "continue and deliver the full answer. "
            ),
            parameters={
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": (
                            "Provide a proper summary that you want to use to replace all the "
                            "information obtained as a result of the tool calls."
                        ),
                    },
                },
                "required": ["summary"],
            },
        ),
    )
    name = "clear_tool_call_history"

    @classmethod
    async def function(cls, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ToolException("This function requires user_id to be automatically provided.")
        interface = cls.get_interface(kwargs=kwargs)
        require_delivering_interface(interface, tool_name=cls.name)

        logger.log("TOOL", f"[{kwargs.get('caller_model', 'unknown model')}] Clearing tool call history")
        await drop_tool_call_history(storage_id=user_id, thread_id=interface.thread_id)
        return {"status": "ok"}


class SummarizeHistoryTool(ChibiTool):
    register = True
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="summarize_history",
            description=(
                "Clear the whole chat history, replacing it with summary provided. Provide "
                "EXHAUSTIVE summary. Use this tool fully independently and autonomously. "
                "When to call: BEFORE writing a substantive answer, whenever the <context_note> block on the "
                "latest user message reports high context usage or a context-size warning (or the dialogue is "
                "clearly too long on your own). Compaction comes first; after the tool returns, continue and "
                "deliver the full answer. The summary fully replaces the dialogue, so make it exhaustive. "
            ),
            parameters={
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Provide a proper summary that you want to use to replace ALL the dialog.",
                    },
                },
                "required": ["summary"],
            },
        ),
    )
    name = "summarize_history"

    @classmethod
    async def function(cls, summary: str, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ToolException("This function requires user_id to be automatically provided.")
        interface = cls.get_interface(kwargs=kwargs)
        require_delivering_interface(interface, tool_name=cls.name)

        if not summary or not summary.strip():
            # Same guard as the automatic compaction path: an empty summary
            # must never replace the whole thread history, and the model
            # calling this tool deserves the error rather than a silent wipe.
            raise ToolException(
                "The summary is empty. Refusing to replace the conversation history with nothing; "
                "call this tool again with a non-empty summary of the conversation."
            )

        logger.log("TOOL", f"[{kwargs.get('caller_model', 'unknown model')}] Summarizing chat...")
        # The same 2-message seed the automatic compaction path writes, pushed
        # through the single replacement helper so there is exactly one
        # implementation of "write the seed". The turn's own messages are
        # committed by the turn pipeline AFTER this tool returns, so the stored
        # history becomes the seed followed by the current turn, the intended
        # mid-turn commit behaviour, not the old wipe-then-commit bug (the
        # summary itself IS persisted here, as the seed's assistant message).
        seed: list[Message] = build_compaction_seed(summary=summary)
        await replace_thread_history(storage_id=user_id, thread_id=interface.thread_id, seed=seed)
        if application_settings.log_prompt_data:
            logger.log("TOOL", f"[{kwargs.get('caller_model', 'unknown model')}] Summary: {summary}")
        return {"status": "ok"}


class LoadSkillTool(ChibiTool):
    register = True
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="load_skill",
            description="Load skill to system prompt.",
            parameters={
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string", "description": "Skill name including file extension if provided"},
                },
                "required": ["skill_name"],
            },
        ),
    )
    name = "load_skill"

    @classmethod
    async def function(cls, skill_name: str, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ValueError("This function requires user_id to be automatically provided.")
        logger.log(
            "TOOL",
            f"[{kwargs.get('caller_model', 'unknown model')}] Loading '{skill_name}' skill for user {user_id}...",
        )
        skill_path = get_skill_path(skill_name)
        if skill_path is None:
            raise ToolException(f"Skill '{skill_name}' does not exist.")

        with open(skill_path, "rt", encoding="utf-8") as skill_file:
            skill_payload = skill_file.read()
            await activate_llm_skill(user_id=user_id, skill_name=skill_name, skill_payload=skill_payload)
        return {"status": "ok"}


class UnloadSkillTool(ChibiTool):
    register = True
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="unload_skill",
            description="Unload activated but unused skill from system prompt.",
            parameters={
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string", "description": "Skill name how it defined"},
                },
                "required": ["skill_name"],
            },
        ),
    )
    name = "unload_skill"

    @classmethod
    async def function(cls, skill_name: str, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ValueError("This function requires user_id to be automatically provided.")
        logger.log(
            "TOOL",
            f"[{kwargs.get('caller_model', 'unknown model')}] Unloading '{skill_name}' skill for user {user_id}...",
        )
        await deactivate_llm_skill(user_id=user_id, skill_name=skill_name)
        return {"status": "ok"}


async def _build_thread_scope_chain(
    memory_instance: LongConversationMemory,
    user_id: int,
    thread_id: int,
) -> list[SearchScope]:
    """Collect the ancestor search scopes of a thread from its fork lineage.

    Walks the lineage chain child → parent → grandparent … and turns every
    ancestor into a scope: its collection name plus the fork boundary of the
    descendant that forked from it, so the requesting thread sees an ancestor's
    memory only up to the fork point. A thread that was never forked from
    anything has no lineage record and yields an empty chain, which keeps its
    original single-collection search behavior.

    Args:
        memory_instance: The long-term memory instance owning collection naming.
        user_id: The storage ID of the user owning the threads; it names the
            collections and keys the stored lineage records.
        thread_id: The ID of the thread the search runs in.

    Returns:
        Ancestor scopes ordered nearest-first; empty when there is no lineage.
    """
    scopes: list[SearchScope] = []
    visited: set[int] = {thread_id}
    current_thread_id = thread_id
    while True:
        lineage = await get_thread_lineage(storage_id=user_id, thread_id=current_thread_id)
        if lineage is None or lineage.parent_thread_id in visited:
            break
        visited.add(lineage.parent_thread_id)
        scopes.append(
            SearchScope(
                collection=memory_instance._get_collection_name(user_id=user_id, thread_id=lineage.parent_thread_id),
                boundary=lineage.boundary_message_id,
            )
        )
        current_thread_id = lineage.parent_thread_id
    return scopes


class SearchInConversationHistoryTool(ChibiTool):
    """Tool to search through conversation history using semantic search.

    This tool allows the AI agent to search through past conversations
    using natural language queries. The search covers the current thread and,
    for a forked thread, the lineage of threads it was forked from — each
    ancestor being visible only up to the fork point. Requires ChromaDB to be
    configured.

    Attributes:
        register: Whether to register this tool (requires memory to be configured).
        name: Tool name.
        definition: Tool definition for OpenAI API.
    """

    register = bool(memory)
    name = "search_in_conversation_history"

    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="search_in_conversation_history",
            description=(
                "Search through your conversation history using semantic search. The search covers the current "
                "thread and its lineage — the threads it was forked from, visible only up to the fork point."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language search query"},
                    "limit": {
                        "type": "integer",
                        "description": ("Maximum number of results to return"),
                        "default": application_settings.memory_search_limit,
                    },
                },
                "required": ["query"],
            },
        ),
    )

    @classmethod
    async def function(
        cls, query: str, limit: int | None = None, **kwargs: Unpack[AdditionalOptions]
    ) -> dict[str, Any]:
        """Search through conversation history.

        The search runs in the current thread's collection and, when the thread
        was forked, in the collections of its ancestors up to their fork points.

        Args:
            query: Natural language search query.
            limit: Maximum number of results (default from settings).
            kwargs: Additional options including user_id.

        Returns:
            Dictionary with search results and count.

        Raises:
            ToolException: If memory is not configured.
            ValueError: If user_id is not provided.
        """
        memory_instance = memory
        if memory_instance is None:
            raise ToolException("Semantic memory is not configured.")

        user_id = kwargs.get("user_id")
        if not user_id:
            raise ValueError("This function requires user_id to be automatically provided.")

        # Read-only, thread-scoped memory search: resolved from the session
        # context so sub-agents search the same parent thread's memory via
        # the injected caller_thread_id (an interface is not required).
        _, thread_id = resolve_session_context(**kwargs)

        scope_chain = await _build_thread_scope_chain(
            memory_instance=memory_instance, user_id=user_id, thread_id=thread_id
        )

        results = await memory_instance.search(
            user_id=user_id,
            query=query,
            n_results=limit or application_settings.memory_search_limit,
            thread_id=thread_id,
            scope_chain=scope_chain,
        )

        if not results:
            return {"message": "No matching conversations found"}

        return {"results": results, "count": len(results)}
