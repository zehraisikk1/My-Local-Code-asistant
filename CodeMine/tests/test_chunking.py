import pytest
from chunking.python_parser import PythonParser
from chunking.generic_parser import GenericParser

def test_python_ast_parsing():
    parser = PythonParser()
    code = """
import os

class UserAuth:
    def __init__(self, username):
        self.username = username
        
    def login(self):
        # Authenticates the user
        return True

def global_helper():
    return "help"
"""
    chunks = parser.parse(code, "test_auth.py")
    
    # We expect chunks:
    # 1. Class UserAuth header & constructor
    # 2. login method
    # 3. global_helper function
    # 4. Global imports chunk
    assert len(chunks) >= 3
    
    # Check that class methods have class_name and function set correctly
    login_chunks = [c for c in chunks if c.function == "login"]
    assert len(login_chunks) == 1
    assert login_chunks[0].class_name == "UserAuth"
    assert "def login(self):" in login_chunks[0].content
    
    # Check standalone function
    helper_chunks = [c for c in chunks if c.function == "global_helper"]
    assert len(helper_chunks) == 1
    assert helper_chunks[0].class_name is None


def test_javascript_brace_parsing():
    parser = GenericParser(language="javascript")
    code = """
const express = require('express');

class PaymentService {
    constructor() {
        this.gateway = 'stripe';
    }

    processPayment(amount) {
        // Processes payment of amount
        console.log("Processing: " + amount);
        return true;
    }
}

function verifyToken(req, res) {
    return true;
}
"""
    chunks = parser.parse(code, "payment.js")
    
    # Expect class block, processPayment block, verifyToken block
    assert len(chunks) >= 2
    
    # Check that verifyToken function is extracted
    token_chunks = [c for c in chunks if c.function == "verifyToken"]
    assert len(token_chunks) == 1
    assert "function verifyToken" in token_chunks[0].content
    
    # Check processPayment method (via brace tracking)
    pay_chunks = [c for c in chunks if c.function == "processPayment"]
    assert len(pay_chunks) == 1
    assert "processPayment(amount)" in pay_chunks[0].content
