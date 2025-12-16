# Copyright (c) Microsoft. All rights reserved.

import asyncio

from agent_framework import (
    Executor,
    WorkflowBuilder,
    WorkflowContext,
    executor,
    handler,
    WorkflowViz,
    AgentExecutorResponse,
)
from typing_extensions import Never
from agent_framework.observability import setup_observability
from models import Person, Salary, Manager, Employee
from dotenv import load_dotenv
from typing import Any

# setting up observability (logging/tracing/metrics) for the agent framework
load_dotenv()
setup_observability(otlp_endpoint="http://localhost:4317")
"""
Step 1: Foundational patterns: Executors and edges

What this example shows
- Two ways to define a unit of work (an Executor node):
    1) Custom class that subclasses Executor with an async method marked by @handler.
         Possible handler signatures:
            - (text: str, ctx: WorkflowContext) -> None,
            - (text: str, ctx: WorkflowContext[str]) -> None, or
            - (text: str, ctx: WorkflowContext[Never, str]) -> None.
         The first parameter is the typed input to this node, the input type is str here.
         The second parameter is a WorkflowContext[T_Out, T_W_Out].
         WorkflowContext[T_Out] is used for nodes that send messages to downstream nodes with ctx.send_message(T_Out).
         WorkflowContext[T_Out, T_W_Out] is used for nodes that also yield workflow
            output with ctx.yield_output(T_W_Out).
         WorkflowContext without type parameters is equivalent to WorkflowContext[Never, Never], meaning this node
            neither sends messages to downstream nodes nor yields workflow output.

    2) Standalone async function decorated with @executor using the same signature.
         Simple steps can use this form; a terminal step can yield output
         using ctx.yield_output() to provide workflow results.

- Fluent WorkflowBuilder API:
    add_edge(A, B) to connect nodes, set_start_executor(A), then build() -> Workflow.

- Running and results:
    workflow.run(initial_input) executes the graph. Terminal nodes yield
    outputs using ctx.yield_output(). The workflow runs until idle.

Prerequisites
- No external services required.
"""


# Example 1: A custom Executor subclass
# ------------------------------------
#
# Subclassing Executor lets you define a named node with lifecycle hooks if needed.
# The work itself is implemented in an async method decorated with @handler.
#
# Handler signature contract:
# - First parameter is the typed input to this node (here: text: str)
# - Second parameter is a WorkflowContext[T_Out], where T_Out is the type of data this
#   node will emit via ctx.send_message (here: T_Out is str)
#
# Within a handler you typically:
# - Compute a result
# - Forward that result to downstream node(s) using ctx.send_message(result)
class UpperCase(Executor):
    def __init__(self, id: str):
        super().__init__(id=id)

    @handler
    async def to_upper_case(self, text: str, ctx: WorkflowContext[str]) -> None:
        """Convert the input to uppercase and forward it to the next node.

        Note: The WorkflowContext is parameterized with the type this handler will
        emit. Here WorkflowContext[str] means downstream nodes should expect str.
        """
        result = text.upper()

        # Send the result to the next executor in the workflow.
        # return result
        await ctx.send_message(result)


# Example 2: A standalone function-based executor
# -----------------------------------------------
#
# For simple steps you can skip subclassing and define an async function with the
# same signature pattern (typed input + WorkflowContext[T_Out, T_W_Out]) and decorate it with
# @executor. This creates a fully functional node that can be wired into a flow.


@executor(id="create_person_executor")
async def create_person(text: str, ctx: WorkflowContext[Person]) -> None:
    """Create a Person object from the input string and yield the workflow output.

    This node yields the final output using ctx.yield_output(result).
    The workflow will complete when it becomes idle (no more work to do).

    The WorkflowContext is parameterized with two types:
    - T_Out = Never: this node does not send messages to downstream nodes.
    - T_W_Out = Person: this node yields workflow output of type Person.
    """
    person = Person(name=text, age=len(text))

    # Send the result to the next executor in the workflow.
    await ctx.send_message(person)
    # await ctx.send_message('sdsds')


@executor(id="reverse_text_executor")
async def reverse_text(text: str, ctx: WorkflowContext[str]) -> None:
    """Reverse the input string and yield the workflow output.

    This node yields the final output using ctx.yield_output(result).
    The workflow will complete when it becomes idle (no more work to do).

    The WorkflowContext is parameterized with two types:
    - T_Out = Never: this node does not send messages to downstream nodes.
    - T_W_Out = str: this node yields workflow output of type str.
    """
    result = text[::-1]

    # Send the result to the next executor in the workflow.
    await ctx.send_message(result)


@executor(id="create_salary_executor")
async def create_salary(person: Person, ctx: WorkflowContext[Salary]) -> None:
    """Create a Salary object from the input string and yield the workflow output.

    This node yields the final output using ctx.yield_output(result).
    The workflow will complete when it becomes idle (no more work to do).

    The WorkflowContext is parameterized with two types:
    - T_Out = Never: this node does not send messages to downstream nodes.
    - T_W_Out = Salary: this node yields workflow output of type Salary.
    """
    salary = Salary(amount=11000.0, currency="USD", person=person)

    # End the workflow by yielding the Salary object as output.
    await ctx.send_message(salary)


@executor(id="create_employee_executor")
async def create_employee(
    salary: Salary, ctx: WorkflowContext[Never, Employee]
) -> None:
    """Create a Salary object from the input string and yield the workflow output.

    This node yields the final output using ctx.yield_output(result).
    The workflow will complete when it becomes idle (no more work to do).

    The WorkflowContext is parameterized with two types:
    - T_Out = Never: this node does not send messages to downstream nodes.
    - T_W_Out = Salary: this node yields workflow output of type Salary.
    """
    print("Creating Employee for:", salary)
    employee = Employee(name=salary.person.name, department="Engineering")

    # End the workflow by yielding the Employee object as output.
    await ctx.yield_output(employee)


@executor(id="create_manager_executor")
async def create_manager(salary: Salary, ctx: WorkflowContext[Never, Manager]) -> None:
    """Create a Manager object from the input string and yield the workflow output.

    This node yields the final output using ctx.yield_output(result).
    The workflow will complete when it becomes idle (no more work to do).

    The WorkflowContext is parameterized with two types:
    - T_Out = Never: this node does not send messages to downstream nodes.
    - T_W_Out = Manager: this node yields workflow output of type Manager.
    """
    print("Creating Manager for:", salary)
    manager = Manager(name=salary.person.name, department="Engineering")

    # End the workflow by yielding the Manager object as output.
    await ctx.yield_output(manager)


def salary_condition_amount(amount: float) -> bool:
    def condition(message: Any) -> bool:
        print(
            f"Evaluating salary condition for message: {message} and amount: {amount}"
        )
        # if not isinstance(message, AgentExecutorResponse):
        #     print("Message is not an AgentExecutorResponse")
        #     return True
        if not isinstance(message, Salary):
            print("Message is not a Salary instance")
            return False
        try:
            # Prefer parsing a structured DetectionResult from the agent JSON text.
            # Using model_validate_json ensures type safety and raises if the shape is wrong.
            salary = Salary.model_validate(message)
            # Route only when the spam flag matches the expected path.
            if salary.amount >= amount:
                print("Salary condition met:", salary)
                return True
            else:
                print("Salary condition not met:", salary)
                return False
        except Exception as e:
            # Fail closed on parse errors so we do not accidentally route to the wrong path.
            # Returning False prevents this edge from activating.
            print("Error parsing Salary from message:", e)
            return False

    return condition


def salary_condition(message: Any) -> bool:
    print("Evaluating salary condition for message:", message)
    # if not isinstance(message, AgentExecutorResponse):
    #     print("Message is not an AgentExecutorResponse")
    #     return True
    if not isinstance(message, Salary):
        print("Message is not a Salary instance")
        return False
    try:
        # Prefer parsing a structured DetectionResult from the agent JSON text.
        # Using model_validate_json ensures type safety and raises if the shape is wrong.
        salary = Salary.model_validate(message)
        # Route only when the spam flag matches the expected path.
        if salary.amount >= 5000.0:
            print("Salary condition met:", salary)
            return True
        else:
            print("Salary condition not met:", salary)
            return False
    except Exception as e:
        # Fail closed on parse errors so we do not accidentally route to the wrong path.
        # Returning False prevents this edge from activating.
        print("Error parsing Salary from message:", e)
        return False


async def main():
    """Build and run a simple 2-step workflow using the fluent builder API."""

    upper_case = UpperCase(id="upper_case_executor")

    # Build the workflow using a fluent pattern:
    # 1) add_edge(from_node, to_node) defines a directed edge upper_case -> reverse_text
    # 2) set_start_executor(node) declares the entry point
    # 3) build() finalizes and returns an immutable Workflow object
    workflow = (
        WorkflowBuilder()
        .add_edge(upper_case, reverse_text)
        .add_edge(reverse_text, create_person)
        .add_edge(create_person, create_salary)
        .add_edge(
            create_salary, create_manager, condition=salary_condition_amount(10000.0)
        )
        .add_edge(
            create_salary, create_employee, condition=salary_condition_amount(1000.0)
        )
        .set_start_executor(upper_case)
        .build()
    )

    # Visualize the workflow structure
    viz = WorkflowViz(workflow)
    # viz.save_pdf('workflow_structure.pdf')
    print(viz.to_mermaid())
    # Run the workflow by sending the initial message to the start node.
    # The run(...) call returns an event collection; its get_outputs() method
    # retrieves the outputs yielded by any terminal nodes.
    events = await workflow.run("Mohamed Hassanin")
    print(events.get_outputs())
    # Summarize the final run state (e.g., IDLE)
    print("Final state:", events.get_final_state())
    # for event in events:
    #     print(event)

    """
    Sample Output:

    ['DLROW OLLEH']
    Final state: WorkflowRunState.IDLE
    """


if __name__ == "__main__":
    asyncio.run(main())
