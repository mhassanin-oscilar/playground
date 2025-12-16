# Copyright (c) Microsoft. All rights reserved.

import asyncio

from agent_framework import (
    ChatAgent,
    ChatMessage,
    Executor,
    ExecutorFailedEvent,
    WorkflowBuilder,
    WorkflowContext,
    WorkflowFailedEvent,
    WorkflowRunState,
    WorkflowStatusEvent,
    handler,
)
from agent_framework._workflows._events import WorkflowOutputEvent
# from agent_framework.azure import AzureOpenAIChatClient
from agent_framework.openai import OpenAIChatClient
from agent_framework.observability import setup_observability
from azure.identity import AzureCliCredential
from typing_extensions import Never
from dotenv import load_dotenv
from pydantic import BaseModel, Field

"""
Step 3: Agents in a workflow with streaming

A Writer agent generates content,
then passes the conversation to a Reviewer agent that finalizes the result.
The workflow is invoked with run_stream so you can observe events as they occur.

Purpose:
Show how to wrap chat agents created by AzureOpenAIChatClient inside workflow executors, wire them with WorkflowBuilder,
and consume streaming events from the workflow. Demonstrate the @handler pattern with typed inputs and typed
WorkflowContext[T_Out, T_W_Out] outputs. Agents automatically yield outputs when they complete.
The streaming loop also surfaces WorkflowEvent.origin so you can distinguish runner-generated lifecycle events
from executor-generated data-plane events.

This example also showcases structured outputs using Pydantic models with the response_format parameter.

Prerequisites:
- Azure OpenAI configured for AzureOpenAIChatClient with required environment variables.
- Authentication via azure-identity. Use AzureCliCredential and run az login before executing the sample.
- Basic familiarity with WorkflowBuilder, executors, edges, events, and streaming runs.
"""


class WriterOutput(BaseModel):
    """Structured output from the Writer agent."""
    
    slogan: str = Field(description="The catchy slogan for the product")
    tone: str = Field(description="The tone used (e.g., energetic, professional, playful)")
    key_features: list[str] = Field(description="Key features highlighted in the slogan")
    target_audience: str = Field(description="Intended target audience")


class ReviewerOutput(BaseModel):
    """Structured output from the Reviewer agent."""
    
    final_slogan: str = Field(description="The reviewed and finalized slogan")
    rating: int = Field(description="Quality rating from 1-10", ge=1, le=10)
    strengths: list[str] = Field(description="Strengths of the slogan")
    improvements_made: list[str] = Field(description="Improvements made during review")
    recommendation: str = Field(description="Final recommendation or notes")


class Writer(Executor):
    """Custom executor that owns a domain specific agent for content generation.

    This class demonstrates:
    - Attaching a ChatAgent to an Executor so it participates as a node in a workflow.
    - Using a @handler method to accept a typed input and forward a typed output via ctx.send_message.
    """

    agent: ChatAgent

    def __init__(self, chat_client: OpenAIChatClient, id: str = "writer"):
        # Create a domain specific agent using your configured OpenAIChatClient.
        self.agent = chat_client.create_agent(
            instructions=(
                "You are an excellent content writer. You create new content and edit contents based on the feedback. "
                "Analyze the request and provide a structured response with the slogan, tone, key features highlighted, "
                "and the target audience you identified."
            ),
            response_format=WriterOutput,
        )
        # Associate this agent with the executor node. The base Executor stores it on self.agent.
        super().__init__(id=id)

    @handler
    async def handle(self, message: ChatMessage, ctx: WorkflowContext[list[ChatMessage]]) -> None:
        """Generate content and forward the updated conversation.

        Contract for this handler:
        - message is the inbound user ChatMessage.
        - ctx is a WorkflowContext that expects a list[ChatMessage] to be sent downstream.

        Pattern shown here:
        1) Seed the conversation with the inbound message.
        2) Run the attached agent to produce assistant messages.
        3) Forward the cumulative messages to the next executor with ctx.send_message.
        """
        # Start the conversation with the incoming user message.
        messages: list[ChatMessage] = [message]
        # Run the agent and extend the conversation with the agent's messages.
        response = await self.agent.run(messages)
        messages.extend(response.messages)
        # Forward the accumulated messages to the next executor in the workflow.
        await ctx.send_message(messages)


class Reviewer(Executor):
    """Custom executor that owns a review agent and completes the workflow."""

    agent: ChatAgent

    def __init__(self, chat_client: OpenAIChatClient, id: str = "reviewer"):
        # Create a domain specific agent that evaluates and refines content.
        self.agent = chat_client.create_agent(
            instructions=(
                "You are an excellent content reviewer. You review the content and provide feedback to the writer. "
                "Provide a structured review with the final slogan, a quality rating, strengths identified, "
                "any improvements you made, and your final recommendation."
            ),
            response_format=ReviewerOutput,
        )
        super().__init__(id=id)

    @handler
    async def handle(self, messages: list[ChatMessage], ctx: WorkflowContext[Never, ReviewerOutput]) -> None:
        """Review the full conversation transcript and yield the final output.

        This node consumes all messages so far. It uses its agent to produce the final structured output,
        then yields the output. The workflow completes when it becomes idle.
        """
        response = await self.agent.run(messages)
        print(f'full response is: {response}')
        print(f'response.text is: {response.text}')
        response_structured: ReviewerOutput = ReviewerOutput.model_validate_json(response.text)
        # The response contains the structured ReviewerOutput
        print(f'response_structured is: {response_structured}')
        await ctx.yield_output(response_structured)


async def main():
    """Build the two node workflow and run it with streaming to observe events."""
    # Create the Azure chat client. AzureCliCredential uses your current az login.
    chat_client = OpenAIChatClient(model_id="gpt-4o-mini")
    # Instantiate the two agent backed executors.
    writer = Writer(chat_client)
    reviewer = Reviewer(chat_client)

    # Build the workflow using the fluent builder.
    # Set the start node and connect an edge from writer to reviewer.
    workflow = WorkflowBuilder().set_start_executor(writer).add_edge(writer, reviewer).build()

    # Run the workflow with the user's initial message and stream events as they occur.
    # This surfaces executor events, workflow outputs, run-state changes, and errors.
    async for event in workflow.run_stream(
        ChatMessage(role="user", text="Create a slogan for a new electric SUV that is affordable and fun to drive.")
    ):
        if isinstance(event, WorkflowStatusEvent):
            prefix = f"State ({event.origin.value}): "
            if event.state == WorkflowRunState.IN_PROGRESS:
                print(prefix + "IN_PROGRESS")
            elif event.state == WorkflowRunState.IN_PROGRESS_PENDING_REQUESTS:
                print(prefix + "IN_PROGRESS_PENDING_REQUESTS (requests in flight)")
            elif event.state == WorkflowRunState.IDLE:
                print(prefix + "IDLE (no active work)")
            elif event.state == WorkflowRunState.IDLE_WITH_PENDING_REQUESTS:
                print(prefix + "IDLE_WITH_PENDING_REQUESTS (prompt user or UI now)")
            else:
                print(prefix + str(event.state))
        elif isinstance(event, WorkflowOutputEvent):
            # Pretty print the structured output
            if isinstance(event.data, ReviewerOutput):
                print(f"\nWorkflow output ({event.origin.value}):")
                print(f"  Final Slogan: {event.data.final_slogan}")
                print(f"  Rating: {event.data.rating}/10")
                print(f"  Strengths: {', '.join(event.data.strengths)}")
                print(f"  Improvements: {', '.join(event.data.improvements_made)}")
                print(f"  Recommendation: {event.data.recommendation}")
            else:
                print(f"Workflow output ({event.origin.value}): {event.data}")
        elif isinstance(event, ExecutorFailedEvent):
            print(
                f"Executor failed ({event.origin.value}): "
                f"{event.executor_id} {event.details.error_type}: {event.details.message}"
            )
        elif isinstance(event, WorkflowFailedEvent):
            details = event.details
            print(f"Workflow failed ({event.origin.value}): {details.error_type}: {details.message}")
        else:
            print(f"{event.__class__.__name__} ({event.origin.value}): {event}")

    """
    Sample Output:

    State (RUNNER): IN_PROGRESS
    ExecutorInvokeEvent (RUNNER): ExecutorInvokeEvent(executor_id=writer)
    ExecutorCompletedEvent (RUNNER): ExecutorCompletedEvent(executor_id=writer)
    ExecutorInvokeEvent (RUNNER): ExecutorInvokeEvent(executor_id=reviewer)
    
    Workflow output (EXECUTOR):
      Final Slogan: Drive the Future. Affordable Adventure, Electrified.
      Rating: 9/10
      Strengths: Clear value proposition, energetic tone, memorable
      Improvements: Enhanced rhythm, added affordability emphasis
      Recommendation: Excellent slogan ready for campaign use
    
    ExecutorCompletedEvent (RUNNER): ExecutorCompletedEvent(executor_id=reviewer)
    State (RUNNER): IDLE
    """


if __name__ == "__main__":
    load_dotenv()
    setup_observability(otlp_endpoint="http://localhost:4317")
    asyncio.run(main())