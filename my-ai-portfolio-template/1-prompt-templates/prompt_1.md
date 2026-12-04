# Prompt 01: Structure of a prompt 

**Task:** Text Generation

## Weak prompt (before)
```
Explain photosynthesis
```

## Improved prompt (after)
```
ROLE: You are a biology teacher
TASK: Explain Photosynthesis to a class 8 student
CONTEXT: The student is having an examination. 
INSTRUCTIONS : Need to respond in 5 bullet points , under 100 words , with one real life example
```

## Scores (1 to 5)
| Tool | Version | Relevance | Format | Tone | Accuracy |
|------|---------|-----------|--------|------|----------|
| ChatGPT | before | 5 | 4 | 5 | 5  |
| ChatGPT | after | 5 | 5  | 3 | 5  |
| Gemini | before |  |  |  |  |
| Gemini | after |  |  |  |  |
| Claude | before |  |  |  |  |
| Claude | after |  |  |  |  |
| Copilot | before |  |  |  |  |
| Copilot | after |  |  |  |  |

## Failure observed
Before prompt engineering , the model dumped a huge response 

## Change made
We structured the prompt with ROLE , TASK , CONTEXT and INSTRUCTTIONS 

## Result after change
Improved

## Honest conclusion
Its performing good 
