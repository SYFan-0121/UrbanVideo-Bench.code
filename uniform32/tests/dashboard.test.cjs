// 功能：回归检查题目选项解析、等待状态与答案高亮。
// Run the real template functions with a small DOM stub; no browser dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const html = fs.readFileSync(path.join(__dirname, '../templates/dashboard.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const renderQA = script.slice(script.indexOf('function renderOptionLogprobs('), script.indexOf('function renderFrames('));
const renderRunStatus = script.slice(script.indexOf('function renderRunStatus()'), script.indexOf('function renderLatestCompleted()'));
const helpers = script.slice(script.indexOf('function parseQuestion('));
const elements = { 'qa-body': {}, 'qa-badge': {}, 'run-status': {} };
const context = vm.createContext({ document: { getElementById: id => elements[id] } });
vm.runInContext(renderQA + renderRunStatus + helpers, context);

const screenshotQuestion = 'Question: If you choose to fly above the rooftops, can you still reach the shop?\n' +
  'Choices: A. I can complete the task but will not see the shopfronts directly.\n' +
  'B. I can complete the task because it offers a faster route.\n' +
  'C. I cannot complete the task because the final destination is at street level.';

test('shows each vote and all scores including zero', () => {
  const scores = context.renderOptionLogprobs([
    {round: 1, vote: 2, values: {A: 0, B: -1.23456, C: null}},
    {round: 2, vote: 1, values: null}
  ]);
  assert.match(scores, /第 1 轮 · 第 2 票/);
  assert.match(scores, /A 0.000 · B -1.235 · C —/);
  assert.match(scores, /第 2 轮 · 第 1 票.*未获取/);
});

test('Choices: A stays in the options, not the question stem', () => {
  const parsed = context.parseQuestion(screenshotQuestion);
  assert.equal(parsed.stem, 'If you choose to fly above the rooftops, can you still reach the shop?');
  assert.deepEqual(Array.from(parsed.options, option => option.key), ['A', 'B', 'C']);
  assert.match(parsed.options[0].text, /^I can complete the task/);
});

test('parses 2 to 7 options with the headings present in the dataset', () => {
  for (let count = 2; count <= 7; count++) {
    for (const heading of ['Choice: ', 'Choices: ', 'Choices:\r\n', 'Options: ', 'choose:\r\nAnswer: ']) {
      const choices = Array.from({ length: count }, (_, i) => `${String.fromCharCode(65 + i)}. Answer ${i}`);
      const parsed = context.parseQuestion(`Question: Where?\r\n${heading}${choices.join('\r\n')}`);
      assert.equal(parsed.stem, 'Where?');
      assert.equal(parsed.options.length, count);
      assert.equal(parsed.options[count - 1].key, String.fromCharCode(64 + count));
    }
  }
});

test('string wrappers stay out of the question and options', () => {
  const parsed = context.parseQuestion('"""\nQuestion: Where?\nchoose:\nAnswer: A. Here\nB. There\n"""');
  assert.equal(parsed.stem, 'Where?');
  assert.equal(parsed.options[1].text, 'There');
});

test('wrapped answer text stays with its option', () => {
  const parsed = context.parseQuestion('Where?\nChoices: A. First line\nsecond line\nB. Other');
  assert.equal(parsed.stem, 'Where?');
  assert.equal(parsed.options[0].text, 'First line\nsecond line');
});

test('bold Question and choose headings stay out of the parsed text', () => {
  const parsed = context.parseQuestion('**Question:** Where?\n**choose:**\nA. Here\nB. There');
  assert.equal(parsed.stem, 'Where?');
  assert.equal(parsed.options.length, 2);
});

test('pending answer is plain status text after the three option cards', () => {
  context.renderQA({ qa_idx: 1, question: screenshotQuestion, correct_answer: 'C' });
  const rendered = elements['qa-body'].innerHTML;
  assert.equal((rendered.match(/class="option(?:\s|\")/g) || []).length, 3);
  assert.match(rendered, /class="answer-status" role="status">等待模型回答<\/p>/);
  assert.doesNotMatch(rendered, /class="verdict/);
  assert.ok(rendered.indexOf('answer-status') > rendered.indexOf('final destination is at street level.'));
});

test('completed answer keeps correct and incorrect option highlighting', () => {
  context.renderQA({ qa_idx: 1, question: screenshotQuestion, correct_answer: 'C', model_answer: 'A' });
  const rendered = elements['qa-body'].innerHTML;
  assert.match(rendered, /class="option model-wrong"><span class="key">A/);
  assert.match(rendered, /class="option correct"><span class="key">C/);
  assert.match(rendered, /class="verdict bad"/);
  assert.doesNotMatch(rendered, /等待模型回答/);
});

test('seventh option is highlighted and missing answers stay pending', () => {
  assert.equal(context.normalizeOption('G'), 'G');
  assert.equal(context.normalizeOption('None'), '');
  const question = 'Where?\n' + Array.from({ length: 7 }, (_, i) => `${String.fromCharCode(65 + i)}. Place ${i}`).join('\n');
  context.renderQA({ qa_idx: 1, question, correct_answer: 'G', model_answer: 'G' });
  assert.match(elements['qa-body'].innerHTML, /class="option correct"><span class="key">G/);
  assert.match(elements['qa-body'].innerHTML, /class="verdict ok"/);
});

test('a stale completed event stays running while questions remain active', () => {
  context.runStatus = { run_state: 'completed', total_questions: 5355, processed_questions: 3403, pending_questions: 1952 };
  context.activeQueue = [{ qa_idx: 202 }];
  context.renderRunStatus();
  assert.equal(elements['run-status'].textContent, '运行中 3403/5355，待处理 1952');
});

test('completed requires counters to confirm every question is processed', () => {
  context.runStatus = { run_state: 'completed', total_questions: 5355, processed_questions: 5355, pending_questions: 0 };
  context.activeQueue = [];
  context.renderRunStatus();
  assert.equal(elements['run-status'].textContent, '全部完成 5355/5355');
});

test('an empty active queue with failed questions shows stopped, not completed', () => {
  context.runStatus = { run_state: 'stopped', total_questions: 5355, processed_questions: 5337, pending_questions: 18 };
  context.activeQueue = [];
  context.renderRunStatus();
  assert.equal(elements['run-status'].textContent, '已停止，待续跑 5337/5355');
});

test('truncated output is shown as failed with its actual token usage', () => {
  const data = {qa_idx: 61, question: screenshotQuestion, status: 'failed',
    generation: {max_tokens: 1024, completion_tokens: 1024, finish_reason: 'length'}};
  context.renderQA(data);
  assert.match(elements['qa-body'].innerHTML, /输出达到 token 上限，未生成有效答案/);
  assert.match(elements['qa-body'].innerHTML, /1024 \/ 1024/);
  assert.doesNotMatch(elements['qa-body'].innerHTML, /等待模型回答/);
  assert.equal(context.inferStage(data), '输出截断，待重试');
});

test('invalid answer format is distinguished from output truncation', () => {
  const data = {qa_idx: 61, question: screenshotQuestion, status: 'failed',
    generation: {max_tokens: 1024, completion_tokens: 31, finish_reason: 'stop'}};
  context.renderQA(data);
  assert.match(elements['qa-body'].innerHTML, /请求失败或未生成有效答案/);
  assert.doesNotMatch(elements['qa-body'].innerHTML, /输出达到 token 上限/);
});
