# JavaScript Complete Notes

## 1. Introduction to JavaScript

JavaScript is a programming language used to create interactive and dynamic web applications. It runs in browsers and can also run on servers using Node.js.

### Features
- Dynamic and interpreted language
- Supports object-oriented and functional programming
- Asynchronous programming with Promises and async/await
- Used for frontend and backend development
- Supports APIs and DOM manipulation

## 2. Variables

JavaScript provides three ways to declare variables: `var`, `let`, and `const`.

```javascript
var name = "Akash";
let age = 25;
const country = "India";

console.log(name);
console.log(age);
console.log(country);
```

- `var`: Function-scoped; avoid it in most modern code.
- `let`: Block-scoped and can be reassigned.
- `const`: Block-scoped and cannot be reassigned.

## 3. Data Types

### Primitive Types

- String
- Number
- Boolean
- Undefined
- Null
- BigInt
- Symbol

```javascript
let username = "Akash";
let age = 25;
let isActive = true;
let result;
let selectedValue = null;
let largeNumber = 12345678901234567890n;

console.log(typeof username);
console.log(typeof age);
console.log(typeof isActive);
console.log(typeof result);
console.log(typeof selectedValue); // "object" — a historical JavaScript quirk
```

### Reference Types

Objects, arrays, and functions are reference types.

```javascript
const user = {
  name: "Akash",
  age: 25
};

const numbers = [10, 20, 30];

console.log(user.name);
console.log(numbers[0]);
```

## 4. Operators

```javascript
let a = 10;
let b = 5;

console.log(a + b);  // Addition
console.log(a - b);  // Subtraction
console.log(a * b);  // Multiplication
console.log(a / b);  // Division
console.log(a % b);  // Remainder
console.log(a ** b); // Exponentiation

console.log(a > b);
console.log(a === b);
console.log(a !== b);

console.log(true && false);
console.log(true || false);
console.log(!true);
```

Prefer `===` and `!==` for strict equality comparisons.

## 5. Conditional Statements

```javascript
const age = 20;

if (age >= 18) {
  console.log("Eligible to vote");
} else {
  console.log("Not eligible to vote");
}
```

### Switch Statement

```javascript
const day = "Monday";

switch (day) {
  case "Monday":
    console.log("Start of the work week");
    break;
  case "Friday":
    console.log("Almost the weekend");
    break;
  default:
    console.log("Regular day");
}
```

### Ternary Operator

```javascript
const age = 20;
const status = age >= 18 ? "Adult" : "Minor";

console.log(status);
```

## 6. Loops

### For Loop

```javascript
for (let i = 1; i <= 5; i++) {
  console.log(i);
}
```

### While Loop

```javascript
let i = 1;

while (i <= 5) {
  console.log(i);
  i++;
}
```

### For...of Loop

Used to iterate over iterable values such as arrays and strings.

```javascript
const fruits = ["Apple", "Banana", "Mango"];

for (const fruit of fruits) {
  console.log(fruit);
}
```

### For...in Loop

Used to iterate over enumerable property keys of an object.

```javascript
const user = {
  name: "Akash",
  age: 25
};

for (const key in user) {
  console.log(key, user[key]);
}
```

## 7. Functions

Functions allow you to reuse code.

### Function Declaration

```javascript
function add(a, b) {
  return a + b;
}

console.log(add(10, 20));
```

### Function Expression

```javascript
const multiply = function (a, b) {
  return a * b;
};

console.log(multiply(4, 5));
```

### Arrow Function

```javascript
const subtract = (a, b) => a - b;

console.log(subtract(10, 5));
```

### Default Parameters

```javascript
function greet(name = "Guest") {
  return `Hello, ${name}!`;
}

console.log(greet());
console.log(greet("Akash"));
```

## 8. Arrays

Arrays store multiple values in a single variable.

```javascript
const numbers = [10, 20, 30, 40];

console.log(numbers[0]);
console.log(numbers.length);

numbers.push(50);
numbers.pop();

numbers.unshift(5);
numbers.shift();

console.log(numbers);
```

### Important Array Methods

```javascript
const numbers = [1, 2, 3, 4, 5];

const doubled = numbers.map(n => n * 2);
const even = numbers.filter(n => n % 2 === 0);
const found = numbers.find(n => n > 3);
const total = numbers.reduce((sum, n) => sum + n, 0);

console.log(doubled);
console.log(even);
console.log(found);
console.log(total);
```

- `map()`: Creates a transformed array.
- `filter()`: Creates an array containing matching elements.
- `find()`: Returns the first matching element.
- `reduce()`: Combines array elements into a single result.
- `forEach()`: Executes a callback for each element.

## 9. Objects

Objects store data as key-value pairs.

```javascript
const user = {
  name: "Akash",
  age: 25,
  city: "Delhi",

  greet() {
    console.log(`Hello, ${this.name}`);
  }
};

console.log(user.name);
console.log(user["city"]);

user.age = 26;
user.greet();
```

### Destructuring

```javascript
const user = {
  name: "Akash",
  age: 25
};

const { name, age } = user;

console.log(name, age);
```

### Spread Operator

```javascript
const original = [1, 2, 3];
const copy = [...original, 4];

console.log(copy);

const user = { name: "Akash", age: 25 };
const updatedUser = { ...user, age: 26 };

console.log(updatedUser);
```

Note: Spread creates a shallow copy, not a deep copy.

## 10. Strings and Template Literals

```javascript
const firstName = "Akash";
const lastName = "Gangwar";

const fullName = `${firstName} ${lastName}`;

console.log(fullName.toUpperCase());
console.log(fullName.toLowerCase());
console.log(fullName.includes("Akash"));
console.log(fullName.slice(0, 5));
console.log(fullName.trim());
```

Template literals use backticks and support interpolation with `${...}`.

## 11. Scope and Hoisting

### Scope

- Global scope: Accessible throughout the relevant global environment.
- Function scope: Variables declared with `var` inside a function.
- Block scope: Variables declared with `let` and `const` inside a block.

```javascript
function example() {
  let message = "Hello";

  if (true) {
    const value = 10;
    console.log(message, value);
  }

  // value is not accessible here.
}

example();
```

### Hoisting

JavaScript processes declarations before executing code, but their behavior differs by declaration type.

```javascript
console.log(value); // undefined
var value = 10;
```

Accessing a `let` or `const` variable before its declaration results in a `ReferenceError` because it is in the temporal dead zone.

## 12. DOM Manipulation

The Document Object Model (DOM) allows JavaScript to interact with HTML elements in a browser.

```html
<h1 id="heading">Hello World</h1>
<button id="button">Click Me</button>

<script>
  const heading = document.getElementById("heading");
  const button = document.getElementById("button");

  button.addEventListener("click", () => {
    heading.textContent = "JavaScript is working!";
  });
</script>
```

Important DOM methods:

- `document.getElementById()`
- `document.querySelector()`
- `document.querySelectorAll()`
- `document.createElement()`
- `element.addEventListener()`
- `element.textContent`

## 13. Events

Events allow JavaScript to respond to user interactions.

```javascript
const button = document.querySelector("#button");

button.addEventListener("click", event => {
  console.log("Button clicked");
  console.log(event.type);
});
```

Common events include `click`, `input`, `change`, `submit`, `keydown`, and `mouseover`.

## 14. Error Handling

Use `try...catch` to handle errors gracefully.

```javascript
try {
  const result = JSON.parse("{invalid json}");
  console.log(result);
} catch (error) {
  console.error("An error occurred:", error.message);
} finally {
  console.log("Execution completed");
}
```

You can also throw custom errors:

```javascript
function divide(a, b) {
  if (b === 0) {
    throw new Error("Division by zero is not allowed");
  }

  return a / b;
}
```

## 15. Promises

A Promise represents the eventual success or failure of an asynchronous operation.

```javascript
const promise = new Promise((resolve, reject) => {
  const success = true;

  if (success) {
    resolve("Operation successful");
  } else {
    reject(new Error("Operation failed"));
  }
});

promise
  .then(result => console.log(result))
  .catch(error => console.error(error.message))
  .finally(() => console.log("Finished"));
```

Promise states:
- Pending
- Fulfilled
- Rejected

## 16. Async/Await

`async` and `await` make Promise-based code easier to read.

```javascript
function getData() {
  return new Promise(resolve => {
    setTimeout(() => resolve("Data received"), 1000);
  });
}

async function main() {
  try {
    const result = await getData();
    console.log(result);
  } catch (error) {
    console.error(error);
  }
}

main();
```

## 17. Fetch API

The Fetch API allows you to make HTTP requests.

```javascript
async function getUsers() {
  try {
    const response = await fetch(
      "https://jsonplaceholder.typicode.com/users"
    );

    if (!response.ok) {
      throw new Error(`HTTP error: ${response.status}`);
    }

    const users = await response.json();
    console.log(users);
  } catch (error) {
    console.error("Failed to fetch users:", error.message);
  }
}

getUsers();
```

Important: `fetch()` does not reject automatically for HTTP error statuses such as 404 or 500. Check `response.ok`.

## 18. Classes and Inheritance

Classes provide syntax for creating objects and implementing inheritance.

```javascript
class Person {
  constructor(name) {
    this.name = name;
  }

  greet() {
    return `Hello, ${this.name}`;
  }
}

class Developer extends Person {
  constructor(name, language) {
    super(name);
    this.language = language;
  }

  introduce() {
    return `${this.greet()}. I use ${this.language}.`;
  }
}

const developer = new Developer("Akash", "JavaScript");

console.log(developer.introduce());
```

## 19. Modules

Modules allow you to organize code across multiple files.

### math.js

```javascript
export function add(a, b) {
  return a + b;
}

export const PI = 3.14159;
```

### app.js

```javascript
import { add, PI } from "./math.js";

console.log(add(10, 20));
console.log(PI);
```

Use JavaScript modules in an appropriate environment, such as a browser with `type="module"` or a Node.js project configured for ES modules.

## 20. Closures

A closure allows a function to access variables from its surrounding lexical scope even after the outer function has returned.

```javascript
function createCounter() {
  let count = 0;

  return function () {
    count++;
    return count;
  };
}

const counter = createCounter();

console.log(counter()); // 1
console.log(counter()); // 2
console.log(counter()); // 3
```

Closures are useful for maintaining private state and creating function factories.

## 21. The `this` Keyword

The value of `this` depends on how a function is called.

```javascript
const user = {
  name: "Akash",

  greet() {
    console.log(this.name);
  }
};

user.greet(); // Akash
```

Arrow functions do not have their own `this`; they inherit it from the surrounding lexical scope.

## 22. JSON

JSON (JavaScript Object Notation) is a common format for exchanging data.

```javascript
const user = {
  name: "Akash",
  age: 25
};

const jsonString = JSON.stringify(user);
console.log(jsonString);

const parsedUser = JSON.parse(jsonString);
console.log(parsedUser.name);
```

## 23. Local Storage

Browser local storage saves string data across browser sessions.

```javascript
localStorage.setItem("username", "Akash");

const username = localStorage.getItem("username");
console.log(username);

localStorage.removeItem("username");
// localStorage.clear() removes all keys for this origin.
```

Store objects as JSON strings:

```javascript
const user = { name: "Akash", age: 25 };

localStorage.setItem("user", JSON.stringify(user));

const savedUser = JSON.parse(localStorage.getItem("user"));
console.log(savedUser);
```

Do not store passwords, API secrets, or sensitive authentication tokens in local storage without carefully considering the security implications.

## 24. ES6+ Features

Important modern JavaScript features include:

- `let` and `const`
- Arrow functions
- Template literals
- Destructuring
- Spread and rest operators
- Default parameters
- Classes
- Modules
- Promises
- Optional chaining
- Nullish coalescing

```javascript
const user = {
  name: "Akash",
  address: {
    city: "Delhi"
  }
};

console.log(user.address?.city);
console.log(user.contact?.phone);

const username = user.name ?? "Guest";
console.log(username);
```

## 25. Basic JavaScript Best Practices

1. Prefer `const` by default and use `let` when reassignment is necessary.
2. Use strict equality (`===`) in most comparisons.
3. Use meaningful variable and function names.
4. Break complex logic into small reusable functions.
5. Handle errors in asynchronous operations.
6. Avoid unnecessary global variables.
7. Validate untrusted input on the server.
8. Avoid inserting untrusted HTML with `innerHTML`.
9. Never expose private API keys in frontend code.
10. Use a formatter and linter, such as Prettier and ESLint.

## 26. Practice Exercises

1. Write a function to check whether a number is even or odd.
2. Find the largest number in an array.
3. Reverse a string without using `reverse()`.
4. Count the frequency of each character in a string.
5. Remove duplicate values from an array.
6. Create a counter using closures.
7. Fetch user data from a public API and display it.
8. Build a to-do list using DOM manipulation.
9. Create a Promise that resolves after two seconds.
10. Build a small CRUD application using JavaScript.

## 27. Recommended Learning Roadmap

1. Variables, data types, and operators
2. Conditions, loops, and functions
3. Arrays, objects, and built-in methods
4. Scope, hoisting, and closures
5. DOM manipulation and events
6. Promises, async/await, and Fetch API
7. ES modules and modern JavaScript
8. Error handling and debugging
9. Testing and clean-code practices
10. Build real-world projects

## Official Documentation

- MDN JavaScript Guide: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide
- MDN JavaScript Reference: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference
- JavaScript.info: https://javascript.info/
- Node.js Documentation: https://nodejs.org/docs/latest/api/
