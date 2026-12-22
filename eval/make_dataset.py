"""Builds tests/data/prompts.jsonl (180 labeled prompts, many domains) with a fixed-seed split.

Split rule (SEED = 42):
  * the 20 prompts from eval.ps1 were used to tune the original regex, so they go to dev only
  * test (60) is drawn only from prompts the old router never saw (10 held-out + new prompts)
  * balanced 30 cheap / 30 strong in test; dev is 60 / 60
Never tune the router on split == "test".
"""
import json, random
from pathlib import Path

SEED = 42

# (prompt, label, domain, source)
ORIGINAL = [
 ("What is a primary key?","cheap","sql"),
 ("What is an index in a database?","cheap","sql"),
 ("What does the SQL SELECT statement do?","cheap","sql"),
 ("What is the difference between INNER JOIN and LEFT JOIN?","cheap","sql"),
 ("Write a query to count users per country","cheap","sql"),
 ("What does NULL mean in SQL?","cheap","sql"),
 ("How do I add a column to an existing table?","cheap","sql"),
 ("What is a foreign key?","cheap","sql"),
 ("Write a query to select all orders from 2024","cheap","sql"),
 ("What is the difference between DELETE and TRUNCATE?","cheap","sql"),
 ("Explain how to optimize a slow SQL query with multiple joins","strong","sql"),
 ("Compare B-tree and hash indexes","strong","sql"),
 ("Write a query to find the second highest salary in each department","strong","sql"),
 ("Design a schema for a ride-sharing app with drivers, riders and trips","strong","sql"),
 ("Why does my query use a sequential scan even though there is an index on the column?","strong","sql"),
 ("Debug this query: it returns duplicate rows after joining orders and customers","strong","sql"),
 ("Write a window function query that ranks employees by salary within each department","strong","sql"),
 ("Explain step by step how a database executes a query with a GROUP BY","strong","sql"),
 ("Write a recursive CTE that lists every employee under a given manager","strong","sql"),
 ("Analyze the trade-offs between normalization and denormalization for a reporting database","strong","sql"),
]
HELDOUT = [
 ("What is a composite key?","cheap","sql"),
 ("How do I rename a table in PostgreSQL?","cheap","sql"),
 ("Write a query to list all customers from India","cheap","sql"),
 ("What does the DISTINCT keyword do?","cheap","sql"),
 ("What is the difference between WHERE and HAVING?","cheap","sql"),
 ("Write a query that returns customers who placed orders in every month of 2024","strong","sql"),
 ("My query on three large tables takes 40 seconds. How can I make it faster?","strong","sql"),
 ("How should I model a many-to-many relationship between students and courses with enrollment dates?","strong","sql"),
 ("Find employees who earn more than the average salary of their department","strong","sql"),
 ("When should I use a materialized view instead of a regular view?","strong","sql"),
]
NEW = [
 # ---- cheap: python
 ("How do I reverse a list in Python?","cheap","python"),
 ("What does the len function return?","cheap","python"),
 ("What is the syntax for a dictionary comprehension?","cheap","python"),
 ("How do I read a text file line by line in Python?","cheap","python"),
 ("What is the difference between a list and a tuple?","cheap","python"),
 ("How do I convert a string to an integer in Python?","cheap","python"),
 ("What does the pass keyword do?","cheap","python"),
 ("How can I check if a key exists in a dictionary?","cheap","python"),
 ("What is a lambda function?","cheap","python"),
 ("How do I install a package with pip?","cheap","python"),
 # ---- cheap: backend
 ("What does HTTP status code 404 mean?","cheap","backend"),
 ("What is a REST API?","cheap","backend"),
 ("What is the difference between GET and POST?","cheap","backend"),
 ("What is JSON?","cheap","backend"),
 ("What does CORS stand for?","cheap","backend"),
 ("What is an environment variable?","cheap","backend"),
 ("How do I create a new git branch?","cheap","backend"),
 ("What is a Docker image?","cheap","backend"),
 ("What is Redis used for?","cheap","backend"),
 # ---- cheap: general
 ("What does API stand for?","cheap","general"),
 ("What is open source software?","cheap","general"),
 ("What is a compiler?","cheap","general"),
 ("What does RAM stand for?","cheap","general"),
 ("What is a variable in programming?","cheap","general"),
 ("Convert 5 kilometers to miles.","cheap","general"),
 ("Give me a one-line definition of machine learning.","cheap","general"),
 ("What is the difference between HTTP and HTTPS?","cheap","general"),
 # ---- cheap: sql
 # ---- strong: python
 ("Write a Python function that merges overlapping time intervals and returns the minimal set.","strong","python"),
 ("My Flask app leaks memory after a few thousand requests. How do I track down the cause?","strong","python"),
 ("Implement an LRU cache in Python without using functools, and tell me the time complexity of each operation.","strong","python"),
 ("I have a 5 GB CSV that does not fit in memory. How should I process it to get per-user totals?","strong","python"),
 ("Write an async scraper that fetches 1000 URLs with at most 20 concurrent requests and retries failures with backoff.","strong","python"),
 ("My unit tests pass locally but fail intermittently in CI. What could cause that and how do I narrow it down?","strong","python"),
 ("Refactor a 400-line function that mixes database access, validation and email sending into something testable.","strong","python"),
 ("Write a decorator that limits a function to N calls per minute for each argument value and is thread safe.","strong","python"),
 ("Given a list of tasks with dependencies, write code that returns a valid execution order or detects a cycle.","strong","python"),
 ("Python threads do not speed up my CPU-bound loop. What should I use instead, and how do I restructure the code?","strong","python"),
 # ---- strong: backend
 ("Sketch the architecture for a URL shortener that must handle 10,000 redirects per second.","strong","backend"),
 ("How would you structure a notification service that sends email, SMS and push messages reliably, even when providers fail?","strong","backend"),
 ("Our API response time doubled after we added a feature, and the database CPU is at 90 percent. Walk me through finding the bottleneck.","strong","backend"),
 ("How should I handle idempotency for a payment endpoint that clients may retry?","strong","backend"),
 ("Users sometimes get logged out at random behind our load balancer. What could be happening and how do I confirm it?","strong","backend"),
 ("How do I make sure two workers never process the same job from a Redis queue, even if one crashes mid-task?","strong","backend"),
 ("Plan a caching strategy for a product catalogue where prices change every few minutes but descriptions rarely change.","strong","backend"),
 ("We are splitting a Django monolith into services. How do I decide the boundaries and migrate gradually?","strong","backend"),
 ("A Celery worker keeps getting killed by the OOM killer in production. How do I find what is consuming the memory?","strong","backend"),
 ("Plan an authentication system with short-lived access tokens, refresh tokens and the ability to revoke a stolen session.","strong","backend"),
 ("How would you build a rate limiter that works correctly across several API servers?","strong","backend"),
 ("Our WebSocket chat drops messages when a server restarts. How do I make delivery reliable?","strong","backend"),
 # ---- strong: sql
 # ---- strong: general
 ("My sorting function is correct but too slow for a million items. How do I find which part dominates the runtime?","strong","general"),
 ("Our team argues about whether to rewrite a legacy system or keep patching it. Help me weigh both options.","strong","general"),
 ("How do I split a large task into pieces so three engineers can work in parallel without constant merge conflicts?","strong","general"),
 ("A teammate's pull request touches 40 files. What is a good way to review it thoroughly?","strong","general"),
 ("I have two weeks to learn Kubernetes for a job. Lay out a day-by-day plan with the essentials only.","strong","general"),
 # ---- cheap: frontend
 ("What does the const keyword do in JavaScript?","cheap","frontend"),
 ("How do I add a click listener to a button in JavaScript?","cheap","frontend"),
 ("What is the difference between == and === in JavaScript?","cheap","frontend"),
 ("What is the DOM?","cheap","frontend"),
 ("How do I center a div horizontally with CSS?","cheap","frontend"),
 # ---- cheap: devops
 ("How do I list running Docker containers?","cheap","devops"),
 ("What does chmod 755 do?","cheap","devops"),
 ("What is a Kubernetes pod?","cheap","devops"),
 ("How do I see which process is using port 8080?","cheap","devops"),
 ("What is CI/CD?","cheap","devops"),
 # ---- cheap: algorithms
 ("What is Big O notation?","cheap","algorithms"),
 ("What is the difference between a stack and a queue?","cheap","algorithms"),
 ("What is a hash map?","cheap","algorithms"),
 ("What does recursion mean?","cheap","algorithms"),
 # ---- cheap: security
 ("What is XSS?","cheap","security"),
 ("What does a firewall do?","cheap","security"),
 ("What is the difference between authentication and authorization?","cheap","security"),
 ("What is DNS?","cheap","security"),
 # ---- cheap: ml
 ("What is overfitting?","cheap","ml"),
 ("How do I load a CSV into a pandas DataFrame?","cheap","ml"),
 ("What does the train test split do?","cheap","ml"),
 # ---- cheap: misc
 ("How do I undo my last git commit?","cheap","general"),
 ("What does git stash do?","cheap","general"),
 ("What is a unit test?","cheap","general"),
 ("What does the HTTP header Content-Type do?","cheap","backend"),
 ("What is an ORM?","cheap","backend"),
 ("How do I generate a random number in Python?","cheap","python"),
 ("What is a webhook?","cheap","backend"),
 # ---- strong: frontend
 ("My React component re-renders on every keystroke and the page feels sluggish. How do I find and fix the cause?","strong","frontend"),
 ("Build a debounced search box in React that cancels stale requests and handles errors.","strong","frontend"),
 ("How should I structure state management for a large React app with deeply nested forms?","strong","frontend"),
 ("A user reports the page is blank only in Safari. How do I track down the cause?","strong","frontend"),
 ("Plan how to migrate a jQuery codebase to a modern framework without freezing feature work.","strong","frontend"),
 # ---- strong: devops
 ("Our Docker image is 2 GB and takes ten minutes to build. How can I shrink it and speed up builds?","strong","devops"),
 ("Plan a zero-downtime deployment for a web app whose release also changes the shape of stored data.","strong","devops"),
 ("A container keeps restarting with exit code 137. How do I work out what is happening?","strong","devops"),
 ("Set up a CI pipeline that runs tests in parallel, caches dependencies and only deploys from the main branch.","strong","devops"),
 ("Our AWS bill tripled this month. How do I find out where the money is going and reduce it?","strong","devops"),
 # ---- strong: algorithms
 ("Find the longest substring without repeating characters in linear time and prove it works.","strong","algorithms"),
 ("Given a stream of numbers, how do I keep track of the median efficiently?","strong","algorithms"),
 ("Write code to find the shortest path in a grid with walls and the ability to break one wall.","strong","algorithms"),
 ("How would I detect that two large files have mostly the same content without comparing them byte by byte?","strong","algorithms"),
 ("Count the number of islands in a grid, then extend it to handle a grid that changes over time.","strong","algorithms"),
 # ---- strong: security
 ("How do I store user passwords safely, and what should happen when I want to upgrade the hashing algorithm later?","strong","security"),
 ("Our API keys were accidentally committed to a public repo. What should we do, in what order?","strong","security"),
 ("Intermittent timeouts happen only between two of our services. How do I narrow down whether it is DNS, network or the app?","strong","security"),
 ("Plan role-based access control for a multi-tenant SaaS app where customers can define their own roles.","strong","security"),
 # ---- strong: ml
 ("My model has 98 percent accuracy in training but 70 percent on new data. What should I check, and in what order?","strong","ml"),
 ("Build a pipeline that cleans a messy customer dataset, handles missing values and flags outliers, and justify the choices.","strong","ml"),
 ("How do I decide how many documents to retrieve and how to chunk them for a RAG app over 10,000 PDFs?","strong","ml"),
 # ---- strong: misc backend / python
 ("Sketch a system for sending 5 million scheduled emails a day with retries and unsubscribe handling.","strong","backend"),
 ("Write a Python script that watches a folder, processes new files in parallel and never processes the same file twice, even after a restart.","strong","python"),
 ("Our Django admin list page takes 30 seconds to load. How do I find the cause and fix it?","strong","python"),
 ("Walk me through making a monolithic Flask app handle 10x more traffic on the same budget.","strong","backend"),
 ("Write a retry helper with exponential backoff and jitter that works for both sync and async functions.","strong","python"),
 ("How should I version a public REST API so I can change response formats without breaking existing clients?","strong","backend"),
]

# Length breakers: short-but-hard (strong) and long-but-easy (cheap), so word count stops predicting the label.
BREAKERS = [
 ("How do I stop a Django signal firing twice?","strong","python"),
 ("My async code deadlocks occasionally. Where do I look?","strong","python"),
 ("How do I dedupe a billion records efficiently?","strong","algorithms"),
 ("Plan a safe rollout for a breaking API change.","strong","backend"),
 ("My Docker build cache never gets reused. Fix?","strong","devops"),
 ("How should I shard a 2 TB Postgres table?","strong","backend"),
 ("Prevent double charges when payment webhooks retry.","strong","backend"),
 ("Migrate a monolith to services without downtime?","strong","backend"),
 ("My React app freezes on large lists. Fix?","strong","frontend"),
 ("How do I find a memory leak in Node?","strong","backend"),
 ("Build an LRU cache with O(1) operations.","strong","algorithms"),
 ("Handle 100k WebSocket connections on one server?","strong","backend"),
 ("Rate limit an API across multiple servers.","strong","backend"),
 ("Zero-downtime schema change on a busy table?","strong","backend"),
 ("Detect cycles in a dependency graph, then order tasks.","strong","algorithms"),
 ("How do I make my CI pipeline faster?","strong","devops"),
 ("Reduce model overfitting on a tiny dataset?","strong","ml"),
 ("Debounce a search input with request cancellation.","strong","frontend"),
 ("Secure a JWT refresh flow against token theft.","strong","security"),
 ("Cron job runs twice on two servers. Fix?","strong","devops"),
 ("I'm just starting to learn Python and following a tutorial that uses lists a lot, so could you tell me what the append method does?","cheap","python"),
 ("My manager mentioned that we should be using an API for this integration, but I've never worked with one. What does API stand for?","cheap","general"),
 ("I'm preparing for an interview tomorrow and keep seeing the term idempotent in job descriptions. Can you give me a short definition of it?","cheap","general"),
 ("We just started using Git at work and I keep hearing about branches, so what exactly is a branch in simple terms?","cheap","general"),
 ("I'm building my first website with HTML and a friend told me about CSS. Can you tell me what CSS is used for?","cheap","frontend"),
 ("Our team uses Docker for everything and I'm new here, so I wanted to ask what a Docker container actually is?","cheap","devops"),
 ("I have a spreadsheet of customer names in a CSV file and want to open it in Python. What is the pandas function to read a CSV?","cheap","ml"),
 ("For a school project I need to define what a database is, so could you give me a one sentence definition I can use?","cheap","general"),
 ("I was reading about web security and ran into the abbreviation HTTPS in the address bar. What does the S at the end stand for?","cheap","security"),
 ("I'm about to deploy to a server and want to be sure there is room first. What Linux command shows the free disk space?","cheap","devops"),
 ("My teacher asked us to write a function that returns the square of a number in Python. What is the syntax for defining a function?","cheap","python"),
 ("I keep seeing error pages while browsing and I'm curious about the numbers that websites use for errors. What does status code 500 mean?","cheap","backend"),
 ("Our new intern is joining on Monday and asked me what Redis is. Can you give me a one line description I can pass along?","cheap","backend"),
 ("I'm migrating my notes to a new laptop and need to copy a folder in the terminal. What is the command to copy a directory in Linux?","cheap","devops"),
 ("While reading the Python docs I noticed the word immutable come up many times. What does it mean for a string to be immutable?","cheap","python"),
 ("I am setting up my first Kubernetes cluster and the guide mentions a namespace in the first step. What is a namespace?","cheap","devops"),
 ("We use JSON for almost everything at my company, but I never learned the syntax properly. How do I write an array in JSON?","cheap","backend"),
 ("I'm applying for Python roles and almost every job post mentions pytest. In one sentence, what is pytest used for?","cheap","python"),
 ("I'm making a flyer for our meetup and need to convert some measurements. How many centimeters are in one inch?","cheap","general"),
 ("A colleague sent me a message full of abbreviations and I'm too embarrassed to ask. What does the abbreviation CRUD stand for?","cheap","backend"),
]

def main():
    rng = random.Random(SEED)
    rows = [dict(prompt=p, label=l, domain=d, source="original", split="dev") for p, l, d in ORIGINAL]
    normal = [dict(prompt=p, label=l, domain=d, source=src) for src, lst in (("heldout", HELDOUT), ("new", NEW)) for p, l, d in lst]
    breakers = [dict(prompt=p, label=l, domain=d, source="breaker") for p, l, d in BREAKERS]
    # test: 30 cheap + 30 strong, of which 10 per label are length breakers (stratified)
    for pool, n_test in ((normal, 20), (breakers, 10)):
        for label in ("cheap", "strong"):
            group = [r for r in pool if r["label"] == label]
            rng.shuffle(group)
            for i, r in enumerate(group):
                r["split"] = "test" if i < n_test else "dev"
    rows += normal + breakers
    assert len({r["prompt"] for r in rows}) == len(rows), "duplicate prompts"
    out = Path(__file__).resolve().parent.parent / "tests" / "data" / "prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} prompts to {out}")


if __name__ == "__main__":
    main()