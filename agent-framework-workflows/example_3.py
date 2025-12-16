# Copyright (c) Microsoft. All rights reserved.

import asyncio
import logging
from collections.abc import MutableSequence, Sequence
from functools import wraps
from typing import Any

from agent_framework import ChatAgent, ChatClientProtocol, ChatMessage, ChatOptions, Context, ContextProvider
# from agent_framework.azure import AzureAIClient
# from agent_framework.azure import AzureOpenAIChatClient
from agent_framework.openai import OpenAIChatClient
from azure.identity.aio import AzureCliCredential
from pydantic import BaseModel
from dotenv import load_dotenv
from agent_framework.observability import setup_observability
from sqlalchemy import over
from typing import override
from opentelemetry import trace
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.instrumentation.asyncio import AsyncioInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource, SERVICE_NAME

logger = logging.getLogger(__name__)


def trace_method(method_name: str, tags: dict[str, str] | None = None):
    """Decorator to add trace logging to async methods.
    
    Args:
        method_name: Name of the span to create
        tags: Optional dictionary of string key-value pairs to add as span attributes
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            tracer = trace.get_tracer(__name__)
            with tracer.start_as_current_span(method_name):
                span = trace.get_current_span()
                
                # Add tags as span attributes if provided
                if tags:
                    for key, value in tags.items():
                        span.set_attribute(key, value)
                
                trace_id = span.get_span_context().trace_id
                span_id = span.get_span_context().span_id
                logger.info(f"TRACE: I am in {method_name} - trace_id={trace_id:032x}, span_id={span_id:016x}")
                return await func(*args, **kwargs)
        return wrapper
    return decorator


class UserInfo(BaseModel):
    name: str | None = None
    age: int | None = None


class UserInfoMemory(ContextProvider):
    def __init__(self, chat_client: ChatClientProtocol, user_info: UserInfo | None = None, **kwargs: Any):
        """Create the memory.

        If you pass in kwargs, they will be attempted to be used to create a UserInfo object.
        """

        self._chat_client = chat_client
        if user_info:
            self.user_info = user_info
        elif kwargs:
            self.user_info = UserInfo.model_validate(kwargs)
        else:
            self.user_info = UserInfo()

    @trace_method("invoked23",tags={"component": "UserInfoMemory"})
    async def invoked(
        self,
        request_messages: ChatMessage | Sequence[ChatMessage],
        response_messages: ChatMessage | Sequence[ChatMessage] | None = None,
        invoke_exception: Exception | None = None,
        **kwargs: Any,
    ) -> None:
        """Extract user information from messages after each agent call."""
        # Check if we need to extract user info from user messages
        print(f'calling invoked with messages: {request_messages}')

        user_messages = [msg for msg in request_messages if hasattr(msg, "role") and msg.role.value == "user"]  # type: ignore

        if (self.user_info.name is None or self.user_info.age is None) and user_messages:
            try:
                # Use the chat client to extract structured information
                result = await self._chat_client.get_response(
                    messages=request_messages,  # type: ignore
                    chat_options=ChatOptions(
                        instructions="Extract the user's name and age from the message if present. "
                        "If not present return nulls.",
                        response_format=UserInfo,
                    ),
                )

                # Update user info with extracted data
                if result.value and isinstance(result.value, UserInfo):
                    if self.user_info.name is None and result.value.name:
                        self.user_info.name = result.value.name
                    if self.user_info.age is None and result.value.age:
                        self.user_info.age = result.value.age

            except Exception:
                pass  # Failed to extract, continue without updating

    @trace_method("invoking45")
    async def invoking(self, messages: ChatMessage | MutableSequence[ChatMessage], **kwargs: Any) -> Context:
        """Provide user information context before each agent call."""
        print(f'calling invoking with messages: {messages}')
        instructions: list[str] = []

        if self.user_info.name is None:
            instructions.append(
                "Ask the user for their name and politely decline to answer any questions until they provide it."
            )
        else:
            instructions.append(f"The user's name is {self.user_info.name}.")

        if self.user_info.age is None:
            instructions.append(
                "Ask the user for their age and politely decline to answer any questions until they provide it."
            )
        else:
            instructions.append(f"The user's age is {self.user_info.age}.")

        # Return context with additional instructions
        instructions = " ".join(instructions)
        print(f'UserInfoMemory providing instructions: {instructions}')
        return Context(instructions=instructions)

    def serialize(self) -> str:
        """Serialize the user info for thread persistence."""
        return self.user_info.model_dump_json()

    @override
    async def thread_created(self, thread_id: str | None) -> None:
        """Handle thread creation if needed."""
        print(f"Thread created with ID: {thread_id}")


async def main():
    # chat_client = AzureOpenAIChatClient()
    # Alternatively, use OpenAIChatClient
    chat_client = OpenAIChatClient()
    user_info=UserInfo(age=25, name="Mohamed")
    # Create the memory provider
    memory_provider = UserInfoMemory(chat_client)
    # memory_provider = UserInfoMemory(chat_client, user_info=user_info)

    # Create the agent with memory
    async with ChatAgent(
        chat_client=chat_client,
        instructions="You are a friendly assistant. Always address the user by their name.",
        context_providers=memory_provider,
    ) as agent:
        # Create a new thread for the conversation
        thread = agent.get_new_thread()


        print(await agent.run("Hello, what is the square root of 9?", thread=thread))
        print(await agent.run("My name is Ruaidhrí", thread=thread))
        print(await agent.run("I am 20 years old", thread=thread))

        # Access the memory component via the thread's get_service method and inspect the memories
        user_info_memory = thread.context_provider.providers[0]  # type: ignore
        if user_info_memory:
            print()
            print(f"MEMORY - User Name: {user_info_memory.user_info.name}")  # type: ignore
            print(f"MEMORY - User Age: {user_info_memory.user_info.age}")  # type: ignore


if __name__ == "__main__":
    load_dotenv()
    
    # Configure OpenTelemetry with resource attributes
    resource = Resource(attributes={
        SERVICE_NAME: "agent-framework-example-3"
    })
    
    # Set up tracer provider
    tracer_provider = TracerProvider(resource=resource)
    otlp_exporter = OTLPSpanExporter(endpoint="http://localhost:4317", insecure=True)
    span_processor = BatchSpanProcessor(otlp_exporter)
    tracer_provider.add_span_processor(span_processor)
    trace.set_tracer_provider(tracer_provider)
    
    # Instrument common libraries
    AsyncioInstrumentor().instrument()
    HTTPXClientInstrumentor().instrument()
    RequestsInstrumentor().instrument()
    LoggingInstrumentor().instrument(set_logging_format=True)
    
    # Setup agent framework observability
    setup_observability(otlp_endpoint="http://localhost:4317")
    
    # Configure logging with trace context
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - [trace_id=%(otelTraceID)s span_id=%(otelSpanID)s] - %(message)s'
    )
    
    asyncio.run(main())