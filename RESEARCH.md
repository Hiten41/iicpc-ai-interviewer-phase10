# RESEARCH.md

## 1. How do companies currently evaluate a candidate’s projects?

Suppose I write on my resume that I built a shopping app. An interviewer might ask me what part I worked on, why I chose a particular database and what I did when an order failed. They might also give me a coding task and see how I go about solving it.

Microsoft mentions asking candidates about their past experience and how they applied their skills. HackerRank also lets interviewers give candidates a project with multiple files and ask them to fix a bug, add a feature or review the code. [Microsoft](https://careers.microsoft.com/v2/global/en/hiring-tips/technical-interviewing) · [HackerRank](https://support.hackerrank.com/articles/7917691813-introduction-to-interview)

## 2. What problems did I see in traditional technical interviews?

If I ask two people to explain their project, one might give me a very good explanation of the whole app. The other might just tell me about a small bug they fixed. I still need to ask both of them what they personally changed and how they checked it.

Another problem is that one interviewer might ask for an example when the answer is vague, while another might just move on to the next question. So the two candidates get different chances to show what they know.

I liked the idea of using the same scoring criteria for everyone and changing the questions based on what each person worked on. [OPM on structured interviews](https://www.opm.gov/frequently-asked-questions/assessment-policy-faq/structured-interviews/what-is-a-structured-interview/)

## 3. Which AI interviewing tools did I look at?

I went through the documentation for two tools.

- **HireVue OnDemand** lets candidates record their answers at a time that works for them. Recruiters can review the interviews side by side. HireVue also offers AI-based assessments. For my use case, if someone says they fixed a bug, I’d want to ask them right away which line they changed and what happened before the fix. That’s difficult to do in a recorded interview. [HireVue whitepaper, page 8](https://www.hirevue.com/wp-content/uploads/2021/06/hirevue-assessments-overview-implementation-whitepaper-2021.pdf#page=8)
- **HackerRank AI Fluency Mock Interview** asks follow-up questions based on the candidate’s answers and gives feedback at the end. I liked how the next question depends on what the person just said. The mock interview focuses on AI fluency. For my problem, I also needed to check what the candidate said against their own code and Git history. [HackerRank](https://help.hackerrank.com/articles/3796809491)

## 4. How did I try to understand the source code?

I started by matching words from the question with file names, function names and the code itself. This works well if the interviewer mentions the function. If they just ask what happens when an order fails, the relevant function might have a completely different name.

I used MiniLM to find code with a similar meaning and combined that with word matching. For Python, I also looked at the syntax tree, imports and function calls. This helped when the function I found called another function in a different file.

I tried searching with and without the linked code. For questions that named the function, the search found all the required lines for 17 out of 20 questions initially. After adding the linked code, it found them for all 20. For questions where I left out the function name, the result stayed at 16 out of 20.

That’s why I kept the links. They helped me find the rest of the code once I knew where to start.

## 5. How did I decide what questions to ask?

I looked at fixed questions, questions generated from the code and follow-ups based on the previous answer.

A fixed list is easy to repeat, but I could end up asking someone about a database when their project doesn’t use one. I went with templates that use details from the code, resume, Git history and job description.

For example, if someone says they fixed a calculation, I can ask them what the old calculation was and what input they used to check the fix. If they only tell me the new formula, I can ask them to work it out for a particular input.

## 6. How did I try to evaluate answers?

I tried matching words, checking whether the code supports what the candidate said, generating a reference answer from the code and asking a model to judge the answer directly. I also tried tracing simple Python expressions for specific inputs.

The problem with word matching is that someone can use all the right words and still get the condition backwards. A generated reference answer can also be wrong.

In one experiment, I used a 1.5B model to read the source code and grade 40 answers. It matched 18 of the 40 expected grades. It gave full marks to 13 answers that didn’t deserve them. Out of those 13, seven were wrong, five were incomplete and one was irrelevant.

I decided to check individual claims against the relevant lines of code and work out the expected result wherever I could.

## 7. How did I handle incorrect or incomplete answers?

Say I ask what changed in a function and what it returns for input 5. The old code was `x + 2` and the new code is `x + 3`.

- **“It used to add 2. Now it adds 3, so the result is 8.”** This covers both parts of the question.
- **“It adds 3 now.”** This gives me part of the answer. I can give partial credit and ask about the old calculation and the result.
- **“It returns 7.”** This is wrong for the current code. I can ask the candidate to walk me through how they got 7.
- **“I made it faster.”** I’d need more evidence to judge that claim.

This is how I wanted the grading to work. I’ve included the actual results and the cases where it went wrong in [SOLUTION.md](./SOLUTION.md).

## 8. What did I explore for the bonus?

I tried a separate search using the GitHub REST API. I searched for public projects using skills from the job description, checked the owner’s public `hireable` flag and looked at recent commits.

If the job required Python, I checked whether a commit added lines to a Python source file. A topic like Docker on a repo was just a hint. Even if I found a matching commit, the person could have copied the code or worked on it with someone else. [GitHub repository search](https://docs.github.com/en/rest/search/search#search-repositories) · [Public user details](https://docs.github.com/en/rest/users/users#get-a-user) · [Commit details](https://docs.github.com/en/rest/commits/commits#get-a-commit)

### Terms and Conditions

GitHub’s terms prohibit using API data for spam or selling users’ personal information to recruiters. They also prohibit sharing API tokens to get around rate limits. GitHub says personal information can only be used for the purpose the user authorised. I treated the public `hireable` flag as a search filter. [GitHub API Terms](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#h-api-terms) · [GitHub’s restrictions on using information](https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies#7-information-usage-restrictions)

I kept the original job description local and sent only the technology filters to GitHub. I spaced requests one second apart and set a limit of 32 requests per run. The script stored no profile database and sent no messages. [GitHub rate limits](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api)

The live test used 12 requests, checked three projects and found zero qualifying matches. I kept the bonus experiment separate from the final interviewer. The public repository excludes the bonus implementation.
