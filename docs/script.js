const documents = [
    {
        title: "Reset Password",
        content: "Users can reset their password from Settings > Security. Click 'Forgot Password' and follow the instructions sent to your email."
    },
    {
        title: "Account Deletion",
        content: "To delete your account, go to Account Settings > Delete Account. This action is permanent and cannot be undone."
    },
    {
        title: "Refund Policy",
        content: "Refunds are processed within 5-7 business days after the return is received. Items must be in original condition."
    },
    {
        title: "Shipping Policy",
        content: "Orders are shipped within 2 business days. Standard shipping takes 5-7 days, express shipping takes 1-2 days."
    },
    {
        title: "Contact Support",
        content: "You can contact support via email at support@example.com or call 1-800-555-1234. Our hours are 9AM-5PM EST."
    },
    {
        title: "Return Process",
        content: "Initiate a return from your order history. Print the prepaid label, attach it to the package, and drop it at any postal office. Return tracking is available in your account."
    },
    {
        title: "Privacy Policy",
        content: "We do not sell your personal data. All information is encrypted at rest and in transit. You can request data deletion by contacting privacy@example.com."
    },
    {
        title: "Payment Methods",
        content: "We accept Visa, Mastercard, American Express, PayPal, and Apple Pay. All transactions are secured with 256-bit encryption."
    },
    {
        title: "Discount Codes",
        content: "Enter your discount code at checkout. Only one code per order. Codes cannot be applied to past purchases. Expiration dates are listed on the promotion."
    },
    {
        title: "Troubleshooting Login",
        content: "If you can't log in, first check your email for account activation. Use 'Forgot Password' on the login page. If the issue persists, clear your browser cache or try a different browser."
    }
];

const stopWords = new Set([
    "a", "an", "and", "are", "at", "can", "do", "for", "from", "how", "i",
    "in", "is", "it", "me", "my", "of", "on", "or", "the", "to", "what",
    "where", "who", "with", "your"
]);

const messagesDiv = document.getElementById("messages");
const userInput = document.getElementById("userInput");
const sendBtn = document.getElementById("sendBtn");

function tokenize(text) {
    return text
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, " ")
        .split(/\s+/)
        .filter((word) => word.length > 1 && !stopWords.has(word));
}

function scoreDocument(queryTokens, documentItem) {
    const titleTokens = tokenize(documentItem.title);
    const contentTokens = tokenize(documentItem.content);
    const allTokens = new Set([...titleTokens, ...contentTokens]);

    return queryTokens.reduce((score, token) => {
        if (titleTokens.includes(token)) return score + 3;
        if (allTokens.has(token)) return score + 1;
        return score;
    }, 0);
}

function findAnswer(question) {
    const queryTokens = tokenize(question);
    if (queryTokens.length === 0) {
        return "Please ask a more specific question.";
    }

    const ranked = documents
        .map((doc) => ({ ...doc, score: scoreDocument(queryTokens, doc) }))
        .sort((a, b) => b.score - a.score);

    if (ranked[0].score < 2) {
        return "I don't have enough information to answer that from the provided knowledge base.";
    }

    return ranked[0].content;
}

function addMessage(text, sender) {
    const div = document.createElement("div");
    const span = document.createElement("span");
    div.className = `message ${sender}`;
    span.textContent = text;
    div.appendChild(span);
    messagesDiv.appendChild(div);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

function sendMessage() {
    const message = userInput.value.trim();
    if (!message) return;

    addMessage(message, "user");
    userInput.value = "";

    window.setTimeout(() => {
        addMessage(findAnswer(message), "assistant");
    }, 250);
}

sendBtn.addEventListener("click", sendMessage);
userInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") sendMessage();
});

document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        userInput.value = chip.textContent;
        sendMessage();
    });
});
