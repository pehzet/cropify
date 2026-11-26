import json
import os

import pandas as pd
import streamlit as st
from openai import OpenAI

from prediction_model.model_interface import (
    class_distribution,
    correlation,
    feature_distribution,
    feature_values_for_class,
    max_feature,
    mean_feature,
    min_feature,
    quantile_feature,
    run_simulation,
    std_feature,
    sum_feature,
    variance_feature,
)


class XAIChatbot:
    def __init__(self, decision_no=None):
        config = st.secrets.get("llm")
        self.client = OpenAI(api_key=config.get("OPENAI_API_KEY"))
        self.decision_no = decision_no
        self.model = config.get("MODEL")
        self.init_messages()
        self.function_config = self.load_function_config()

    def _get_decision_case(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        decisions_file = os.path.join(
            current_dir, "prediction_model", "data", "test_cases.csv"
        )
        decisions = pd.read_csv(decisions_file)
        decisions = decisions.drop("label", axis=1)
        return json.dumps(decisions.iloc[self.decision_no - 1].to_dict())

    def init_messages(self):
        self.messages = []
        decision_values = self._get_decision_case()

        instruction_message = self.create_instruction_message(
            placeholder=["{{ decision_values }}"],
            placeholder_value=[decision_values],
        )
        self.messages.append(instruction_message)
        self.messages.append(self.create_img_message())

    def load_function_config(self):
        with open("function_config.json", "r") as f:
            function_config = json.load(f)
        return function_config

    def create_instruction_message(
        self, placeholder: list = None, placeholder_value: list = None
    ):
        with open("instructions.txt", "r", encoding="utf-8") as f:
            message = f.read()
        if placeholder:
            for p, v in zip(placeholder, placeholder_value):
                p = str(p)
                v = str(v)
                message = message.replace(p, v)
        return {"role": "system", "content": message}
    def get_messages(self):
        return self.messages
    def create_img_message(self):
        img_url = st.secrets.get("image").get("img_url")
        message = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Here is the image with a the global feature importance based on SHAP values. Don't go into it for now. Only when I explicitly ask for it.",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": img_url},
                },
            ],
        }
        return message
    def _create_message(self, role, content):
        return {
            "role": role,
            "content": content
        }
    def handle_tool_calls(self, tool_calls):
        tool_outputs = []
        for tool_call in tool_calls:
            fn_name = tool_call.function.name
            fn_args = tool_call.function.arguments

            if fn_name == "sum_feature":
                output = sum_feature(fn_args)

            elif fn_name == "mean_feature":
                output = mean_feature(fn_args)

            elif fn_name == "quantile_feature":
                output = quantile_feature(fn_args)

            elif fn_name == "variance_feature":
                output = variance_feature(fn_args)

            elif fn_name == "std_feature":
                output = std_feature(fn_args)

            elif fn_name == "min_feature":
                output = min_feature(fn_args)

            elif fn_name == "max_feature":
                output = max_feature(fn_args)

            elif fn_name == "correlation":
                output = correlation(fn_args)

            elif fn_name == "class_distribution":
                output = class_distribution(fn_args)

            elif fn_name == "feature_values_for_class":
                output = feature_values_for_class(fn_args)

            elif fn_name == "feature_distribution":
                output = feature_distribution(fn_args)

            elif fn_name == "run_simulation":
                output = run_simulation(fn_args)
            tool_outputs.append(
                {"tool_call_id": tool_call.id, "output": output}
            )

        return tool_outputs
    def create_tool_messages(self, tool_outputs):
        msgs = []
        for output in tool_outputs:
            msgs.append(
                {
                    "role": "tool",
                    "content": str(output["output"]),
                    "tool_call_id": output["tool_call_id"],
                }
            )

        return msgs
    def get_completion(self):
        print("Creating completion")

        return self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            tools=self.function_config
        )
    def add_tool_call_prior_response_to_messages(self, response):
        tool_call_array = []
        for tool_call in response.tool_calls:
            tool_call_array.append({
                "id": tool_call.id,
                "type": tool_call.type,
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments
                }
            })
        obj = {
            "role": "assistant",
            "content": None,
            "tool_calls": tool_call_array,
        }
        self.messages.append(obj)
    def chat(self, msg):
        message = self._create_message("user", msg)
        self.messages.append(message)
        completion = self.get_completion()
        response = completion.choices[0].message
        while response.tool_calls:
            self.add_tool_call_prior_response_to_messages(response)
            tool_outputs = self.handle_tool_calls(response.tool_calls)
            tool_msgs = self.create_tool_messages(tool_outputs)

            for tool_msg in tool_msgs:
                self.messages.append(tool_msg)
            completion = self.get_completion()
            response = completion.choices[0].message
        response_oai = self._create_message("assistant", response.content)
        self.messages.append(response_oai)

        return response.content
