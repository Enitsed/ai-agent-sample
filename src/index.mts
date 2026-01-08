import * as z from 'zod';
import { input } from '@inquirer/prompts';
import chalk from 'chalk';
import { ChatOllama } from '@langchain/ollama';
import { tool } from '@langchain/core/tools';
import { BaseMessage, HumanMessage, SystemMessage, ToolMessage, AIMessage } from '@langchain/core/messages';

const llm = new ChatOllama({
  model: 'llama3-groq-tool-use:8b',
  temperature: 0.7,
  maxRetries: 2,
});

const weatherTool = tool((_) => 'Da weather is weatherin', {
  name: 'get_current_weather',
  verbose: true,
  description: 'Get the current weather in a given location',
});

const llmWithTools = llm.bindTools([weatherTool]);

// 대화 히스토리를 배열로 관리
const messages: BaseMessage[] = [
  new SystemMessage(
    "Answer the following questions as best you can. You have access to the following tools: 'get_current_weather'"
  ),
];

// 스트리밍으로 응답을 받는 함수
async function streamResponse(messages: BaseMessage[]) {
  const stream = await llmWithTools.stream(messages);

  let fullContent = '';
  let toolCalls: any[] = [];

  process.stdout.write(chalk.blue('\n🤖 Assistant: '));

  for await (const chunk of stream) {
    // 텍스트 컨텐츠 스트리밍
    if (chunk.content) {
      process.stdout.write(chalk.blue(chunk.content));
      fullContent += chunk.content;
    }

    // tool_calls 수집
    if (chunk.tool_calls && chunk.tool_calls.length > 0) {
      toolCalls = chunk.tool_calls;
    }
  }

  process.stdout.write('\n');

  return new AIMessage({
    content: fullContent,
    tool_calls: toolCalls,
  });
}

// 도구 호출 처리
async function handleToolCalls(aiMessage: AIMessage) {
  if (!aiMessage.tool_calls || aiMessage.tool_calls.length === 0) {
    return null;
  }

  const toolCall = aiMessage.tool_calls[0];
  console.log(chalk.yellow(`\n⚡ 도구 호출: ${toolCall.name}`));
  console.log(chalk.gray(`   인자: ${JSON.stringify(toolCall.args)}`));

  const toolResult = await weatherTool.invoke(toolCall.args);
  console.log(chalk.green(`✓ 도구 결과: ${toolResult}\n`));

  return new ToolMessage({
    content: String(toolResult),
    tool_call_id: toolCall.id!,
  });
}

// 메인 채팅 루프
async function chat() {
  console.log(chalk.bold.cyan('\n╔════════════════════════════════════════╗'));
  console.log(chalk.bold.cyan('║   🤖 AI 채팅 시작!                     ║'));
  console.log(chalk.bold.cyan('║   종료하려면 Ctrl+C 또는 빈 입력       ║'));
  console.log(chalk.bold.cyan('╚════════════════════════════════════════╝\n'));

  while (true) {
    try {
      // 사용자 입력 받기
      const userInput = await input({
        message: chalk.green('You'),
      });

      // 빈 입력이면 종료
      if (!userInput.trim()) {
        console.log(chalk.yellow('\n👋 채팅을 종료합니다.'));
        break;
      }

      // 사용자 메시지 추가
      messages.push(new HumanMessage(userInput));

      // AI 응답 스트리밍
      const aiResponse = await streamResponse(messages);
      messages.push(aiResponse);

      // 도구 호출이 있으면 처리
      const toolMessage = await handleToolCalls(aiResponse);
      if (toolMessage) {
        messages.push(toolMessage);

        // 도구 결과를 바탕으로 최종 응답 생성
        const finalResponse = await streamResponse(messages);
        messages.push(finalResponse);
      }

      console.log(); // 빈 줄 추가
    } catch (error) {
      // Ctrl+C 등으로 종료
      console.log(chalk.yellow('\n\n👋 채팅을 종료합니다.'));
      break;
    }
  }
}

// 채팅 시작
chat();
