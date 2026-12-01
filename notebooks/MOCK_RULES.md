# How to take a mock exam

Use a CPU runtime. Run Setup before you start the 60-minute timer. These are practice exams adapted from past problems, not official USAAIO papers.

- Use only the imports already in Setup. Do not add imports, even temporarily.
- Edit the answer cells only. Keep the hints and instructor answers closed until you finish.
- When a task says no loops, that includes `for`, `while`, and comprehensions. Use one explicit training loop only where the task allows it.
- A task marked `PURE` bans loops, `np.linalg`, `@`, matrix-product functions such as `dot` and `einsum`, and transpose operations.
- Follow the requested output shape, data type, random seed, and seed reset. Round printed values to four decimal places when asked.
- In grouped-query attention, share keys and values through broadcasting. Do not copy them to make more heads.
- Write down your shape predictions before running your code. After grading, check your written reasoning and plots yourself.

Each exam is worth 100 points. A problem earns its points only when every checked part passes. The grader can catch common rule violations, but it cannot check everything you write.
