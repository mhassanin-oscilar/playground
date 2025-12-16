# Copyright (c) Microsoft. All rights reserved.

import asyncio

from agent_framework import (
    BaseAgent,
    BaseChatClient,
    ChatAgent,
    ChatMessage,
    Executor,
    WorkflowBuilder,
    WorkflowContext,
    handler,
)

# from agent_framework.azure import AzureOpenAIChatClient
from agent_framework.openai import OpenAIChatClient
from agent_framework.observability import setup_observability
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pprint import pprint
from typing import Never

"""
Step 4: Product Development Pipeline with 4 Agents and Structured Outputs

A sequential workflow demonstrating a complete product development cycle:
1. ProductIdeaGenerator - Generates initial product concept
2. MarketAnalyzer - Analyzes market viability and competition
3. FeatureDesigner - Designs detailed features based on market analysis
4. LaunchPlanner - Creates comprehensive launch strategy

Purpose:
Demonstrate advanced workflow patterns with:
- Strongly typed Pydantic models for each agent's input and output
- response_format for structured outputs from each agent
- WorkflowContext[T_In, T_Out] with proper type annotations
- Sequential data flow where each agent consumes the previous agent's structured output
- Complex nested Pydantic models showing real-world data structures

Prerequisites:
- Azure OpenAI configured for AzureOpenAIChatClient with required environment variables.
- Authentication via azure-identity. Use AzureCliCredential and run az login before executing the sample.
- Basic familiarity with WorkflowBuilder, executors, edges, and streaming runs.
"""


# ============================================================================
# Pydantic Models for Structured Outputs
# ============================================================================


class ProductIdea(BaseModel):
    """Structured output from the ProductIdeaGenerator agent."""

    product_name: str = Field(description="Name of the product")
    category: str = Field(
        description="Product category (e.g., SaaS, Hardware, Mobile App)"
    )
    problem_statement: str = Field(description="The problem this product solves")
    target_market: str = Field(description="Primary target market segment")
    unique_value_proposition: str = Field(description="What makes this product unique")
    estimated_development_time: str = Field(
        description="Rough timeline for development"
    )
    technology_stack: list[str] = Field(description="Recommended technologies")


class CompetitorAnalysis(BaseModel):
    """Analysis of a single competitor."""

    name: str = Field(description="Competitor name")
    strengths: list[str] = Field(description="Their key strengths")
    weaknesses: list[str] = Field(description="Their weaknesses or gaps")
    market_share: str = Field(description="Estimated market share or positioning")


class MarketAnalysis(BaseModel):
    """Structured output from the MarketAnalyzer agent."""

    market_size: str = Field(description="Total addressable market size")
    growth_rate: str = Field(description="Market growth rate and trends")
    competitors: list[CompetitorAnalysis] = Field(
        description="Top 3-5 competitors analysis"
    )
    competitive_advantages: list[str] = Field(description="Our competitive advantages")
    market_risks: list[str] = Field(description="Key market risks and challenges")
    go_to_market_recommendation: str = Field(
        description="Recommended market entry strategy"
    )
    viability_score: int = Field(description="Market viability score 1-10", ge=1, le=10)


class Feature(BaseModel):
    """Detailed feature specification."""

    name: str = Field(description="Feature name")
    description: str = Field(description="Detailed feature description")
    priority: str = Field(description="Priority: Critical, High, Medium, or Low")
    user_story: str = Field(description="User story for this feature")
    acceptance_criteria: list[str] = Field(description="Acceptance criteria")
    estimated_effort: str = Field(description="Development effort estimate")
    dependencies: list[str] = Field(description="Dependencies on other features")


class FeatureDesign(BaseModel):
    """Structured output from the FeatureDesigner agent."""

    mvp_features: list[Feature] = Field(description="Minimum Viable Product features")
    future_features: list[Feature] = Field(description="Post-MVP feature roadmap")
    technical_architecture: str = Field(
        description="High-level technical architecture overview"
    )
    scalability_considerations: list[str] = Field(description="Key scalability factors")
    security_requirements: list[str] = Field(
        description="Security and compliance requirements"
    )
    integration_points: list[str] = Field(description="Third-party integrations needed")


class Timeline(BaseModel):
    """Timeline phase details."""

    phase: str = Field(description="Phase name")
    duration: str = Field(description="Duration estimate")
    key_milestones: list[str] = Field(description="Key milestones in this phase")
    deliverables: list[str] = Field(description="Expected deliverables")


class LaunchPlan(BaseModel):
    """Structured output from the LaunchPlanner agent - final workflow output."""

    product_summary: str = Field(description="Executive summary of the product")
    launch_timeline: list[Timeline] = Field(
        description="Detailed launch timeline phases"
    )
    marketing_channels: list[str] = Field(description="Recommended marketing channels")
    pricing_strategy: str = Field(description="Recommended pricing model and strategy")
    success_metrics: list[str] = Field(description="KPIs to measure launch success")
    budget_estimate: str = Field(description="Overall budget estimate")
    risk_mitigation: list[str] = Field(
        description="Key risks and mitigation strategies"
    )
    first_100_days_plan: list[str] = Field(
        description="Action items for first 100 days post-launch"
    )


# ============================================================================
# Executor Implementations with Strongly Typed Handlers
# ============================================================================


class ProductIdeaGenerator(Executor):
    """First agent: Generates initial product concept from user input."""

    agent: ChatAgent

    def __init__(
        self, chat_client: BaseChatClient, id: str = "product_idea_generator"
    ):
        self.agent = chat_client.create_agent(
            instructions=(
                "You are an innovative product strategist and idea generator. "
                "Based on the user's input or problem domain, generate a comprehensive product idea. "
                "Think creatively about the problem, target market, and unique value proposition. "
                "Consider modern technology trends and market opportunities. "
                "Provide a structured product concept with all required fields."
            ),
            response_format=ProductIdea,
        )
        super().__init__(id=id)

    @handler
    async def handle(
        self, message: ChatMessage, ctx: WorkflowContext[ProductIdea]
    ) -> None:
        """
        Generate product idea from user's initial message.

        Args:
            message: User's initial ChatMessage with the problem domain or idea seed
            ctx: WorkflowContext that will forward ProductIdea to the next agent
        """
        messages: list[ChatMessage] = [message]
        response = await self.agent.run(messages)

        # Parse structured output
        product_idea = ProductIdea.model_validate_json(response.text)
        print(f"\n📋 PRODUCT IDEA GENERATED:")
        print(f"  Product: {product_idea.product_name}")
        print(f"  Category: {product_idea.category}")
        print(f"  Problem: {product_idea.problem_statement}\n")

        # Forward structured output to next agent
        await ctx.send_message(product_idea)


class MarketAnalyzer(Executor):
    """Second agent: Analyzes market viability based on the product idea."""

    agent: ChatAgent

    def __init__(self, chat_client: BaseChatClient, id: str = "market_analyzer"):
        self.agent = chat_client.create_agent(
            instructions=(
                "You are an expert market analyst and business strategist. "
                "Analyze the product idea for market viability, competition, and opportunities. "
                "Research the competitive landscape, identify key competitors, and assess market size. "
                "Provide realistic insights about market dynamics, growth potential, and competitive positioning. "
                "Consider both opportunities and risks in your analysis."
            ),
            response_format=MarketAnalysis,
        )
        super().__init__(id=id)

    @handler
    async def handle(
        self, product_idea: ProductIdea, ctx: WorkflowContext[MarketAnalysis]
    ) -> None:
        """
        Analyze market for the product idea.

        Args:
            product_idea: Strongly typed ProductIdea from previous agent
            ctx: WorkflowContext that will forward MarketAnalysis to next agent
        """
        # Convert structured input to message for the agent
        analysis_prompt = f"""Analyze the market viability for this product:

Product Name: {product_idea.product_name}
Category: {product_idea.category}
Problem Statement: {product_idea.problem_statement}
Target Market: {product_idea.target_market}
Unique Value Proposition: {product_idea.unique_value_proposition}

Provide a comprehensive market analysis including competitors, market size, risks, and recommendations."""

        messages = [ChatMessage(role="user", text=analysis_prompt)]
        response = await self.agent.run(messages)

        # Parse structured output
        market_analysis = MarketAnalysis.model_validate_json(response.text)
        print(f"\n📊 MARKET ANALYSIS COMPLETED:")
        print(f"  Market Size: {market_analysis.market_size}")
        print(f"  Viability Score: {market_analysis.viability_score}/10")
        print(f"  Competitors Analyzed: {len(market_analysis.competitors)}\n")

        # Forward structured output to next agent
        await ctx.send_message(market_analysis)


class FeatureDesigner(Executor):
    """Third agent: Designs detailed features based on market analysis."""

    agent: ChatAgent

    def __init__(self, chat_client: BaseChatClient, id: str = "feature_designer"):
        self.agent = chat_client.create_agent(
            instructions=(
                "You are a senior product designer and technical architect. "
                "Based on the market analysis, design a comprehensive feature set for the product. "
                "Create detailed specifications for MVP features and future roadmap. "
                "Consider user needs, competitive advantages, technical feasibility, and scalability. "
                "Write clear user stories and acceptance criteria. "
                "Prioritize features strategically to deliver maximum value early."
            ),
            response_format=FeatureDesign,
        )
        super().__init__(id=id)

    @handler
    async def handle(
        self, market_analysis: MarketAnalysis, ctx: WorkflowContext[FeatureDesign]
    ) -> None:
        """
        Design features based on market analysis.

        Args:
            market_analysis: Strongly typed MarketAnalysis from previous agent
            ctx: WorkflowContext that will forward FeatureDesign to final agent
        """
        # Convert structured input to message for the agent
        design_prompt = f"""Design a comprehensive feature set based on this market analysis:

Market Size: {market_analysis.market_size}
Growth Rate: {market_analysis.growth_rate}
Competitive Advantages: {', '.join(market_analysis.competitive_advantages)}
Market Risks: {', '.join(market_analysis.market_risks)}
Go-to-Market Recommendation: {market_analysis.go_to_market_recommendation}

Competitors:
{chr(10).join([f"- {c.name}: Strengths: {', '.join(c.strengths[:2])}" for c in market_analysis.competitors[:3]])}

Design MVP features that leverage our competitive advantages and mitigate market risks.
Also plan future features for post-MVP phases."""

        messages = [ChatMessage(role="user", text=design_prompt)]
        response = await self.agent.run(messages)

        # Parse structured output
        feature_design = FeatureDesign.model_validate_json(response.text)
        print(f"\n🎨 FEATURE DESIGN COMPLETED:")
        print(f"  MVP Features: {len(feature_design.mvp_features)}")
        print(f"  Future Features: {len(feature_design.future_features)}")
        print(f"  Integration Points: {len(feature_design.integration_points)}\n")

        # Forward structured output to final agent
        await ctx.send_message(feature_design)


class LaunchPlanner(Executor):
    """Fourth agent: Creates comprehensive launch strategy and plan."""

    agent: ChatAgent

    def __init__(self, chat_client: BaseChatClient, id: str = "launch_planner"):
        self.agent = chat_client.create_agent(
            instructions=(
                "You are a strategic launch consultant and go-to-market expert. "
                "Create a comprehensive launch plan with timeline, marketing strategy, pricing, and success metrics. "
                "Consider the technical features, market conditions, and competitive landscape. "
                "Provide realistic timelines, budget estimates, and actionable plans. "
                "Focus on measurable outcomes and clear milestones. "
                "Think about both short-term launch activities and long-term growth strategy."
            ),
            response_format=LaunchPlan,
        )
        super().__init__(id=id)

    @handler
    async def handle(
        self, feature_design: FeatureDesign, ctx: WorkflowContext[Never, LaunchPlan]
    ) -> None:
        """
        Create launch plan based on feature design.

        Args:
            feature_design: Strongly typed FeatureDesign from previous agent
            ctx: WorkflowContext that will yield the final LaunchPlan output
        """
        # Convert structured input to message for the agent
        mvp_summary = "\n".join(
            [
                f"- {f.name} ({f.priority}): {f.description[:100]}..."
                for f in feature_design.mvp_features[:5]
            ]
        )

        plan_prompt = f"""Create a comprehensive launch plan based on this feature design:

MVP Features ({len(feature_design.mvp_features)} total):
{mvp_summary}

Technical Architecture: {feature_design.technical_architecture}
Scalability Considerations: {', '.join(feature_design.scalability_considerations[:3])}
Security Requirements: {', '.join(feature_design.security_requirements[:3])}
Integration Points: {', '.join(feature_design.integration_points[:3])}

Create a detailed launch plan with timeline, marketing channels, pricing strategy, 
budget estimates, success metrics, and risk mitigation strategies."""

        messages = [ChatMessage(role="user", text=plan_prompt)]
        response = await self.agent.run(messages)

        # Parse structured output
        launch_plan = LaunchPlan.model_validate_json(response.text)
        print(f"\n🚀 LAUNCH PLAN COMPLETED:")
        print(f"  Timeline Phases: {len(launch_plan.launch_timeline)}")
        print(f"  Marketing Channels: {len(launch_plan.marketing_channels)}")
        print(f"  Success Metrics: {len(launch_plan.success_metrics)}")
        print(f"  Budget: {launch_plan.budget_estimate}\n")

        # Yield final structured output
        await ctx.yield_output(launch_plan)


# ============================================================================
# Main Workflow Execution
# ============================================================================


def get_base_chat_agent() -> BaseChatClient:
    from agent_framework.openai import OpenAIChatClient
    from agent_framework.anthropic import AnthropicClient
    
    """Helper to create the base chat client."""
    feature_flag = False
    if feature_flag:
        client = AnthropicClient(api_key="xxx", model_id="claude-2")
    else:
        client = OpenAIChatClient(model_id="gpt-4o-mini")
    return client


async def main():
    """Build the 4-agent sequential workflow and execute it."""
    print("=" * 80)
    print("PRODUCT DEVELOPMENT PIPELINE - 4 Agent Sequential Workflow")
    print("=" * 80)

    # Create the chat client
    chat_client = get_base_chat_agent()

    # Instantiate all four agents
    idea_generator = ProductIdeaGenerator(chat_client)
    market_analyzer = MarketAnalyzer(chat_client)
    feature_designer = FeatureDesigner(chat_client)
    launch_planner = LaunchPlanner(chat_client)

    # Build the sequential workflow
    # ProductIdeaGenerator -> MarketAnalyzer -> FeatureDesigner -> LaunchPlanner
    workflow = (
        WorkflowBuilder()
        .set_start_executor(idea_generator)
        .add_edge(idea_generator, market_analyzer)
        .add_edge(market_analyzer, feature_designer)
        .add_edge(feature_designer, launch_planner)
        .build()
    )

    # Execute the workflow with user's initial product concept
    initial_message = ChatMessage(
        role="user",
        text=(
            "I want to create a solution for small businesses struggling with inventory management. "
            "They often use spreadsheets which lead to errors, stockouts, and overstock situations. "
            "The solution should be affordable and easy to use for non-technical users."
        ),
    )

    print("\n💭 USER INPUT:")
    print(f"  {initial_message.text}\n")
    print("-" * 80)

    # Run the workflow
    result = await workflow.run(initial_message)
    outputs = result.get_outputs()

    print("=" * 80)
    print("WORKFLOW COMPLETED - FINAL OUTPUT")
    print("=" * 80)

    if len(outputs) == 1:
        # Parse and display the final LaunchPlan
        final_plan = LaunchPlan.model_validate(outputs[0])

        print(f"\n📄 PRODUCT SUMMARY:")
        print(f"  {final_plan.product_summary}\n")

        print(f"📅 LAUNCH TIMELINE:")
        for timeline in final_plan.launch_timeline:
            print(f"  Phase: {timeline.phase} ({timeline.duration})")
            print(f"    Milestones: {', '.join(timeline.key_milestones[:2])}")

        print(f"\n💰 PRICING STRATEGY:")
        print(f"  {final_plan.pricing_strategy}\n")

        print(f"📈 SUCCESS METRICS:")
        for metric in final_plan.success_metrics[:5]:
            print(f"  - {metric}")

        print(f"\n💵 BUDGET ESTIMATE:")
        print(f"  {final_plan.budget_estimate}\n")

        print(f"✅ FIRST 100 DAYS ACTION ITEMS:")
        for idx, action in enumerate(final_plan.first_100_days_plan[:5], 1):
            print(f"  {idx}. {action}")

        print("\n" + "=" * 80)
        print("Full structured output:")
        pprint(final_plan.model_dump(), width=120)
    else:
        print(f"⚠️  Unexpected number of outputs: {len(outputs)}")


if __name__ == "__main__":
    load_dotenv()
    # setup_observability(otlp_endpoint="http://localhost:4317")
    asyncio.run(main())
