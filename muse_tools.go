package main

import (
	"encoding/json"
	"fmt"
	"html"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

const (
	museToolsHead = `In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata`
	museToolsTail = `

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as ` + "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`" + `)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.`
	museRecipients = `Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
`
	museRecipientTool = `- "tool" or "[tool name]": the name of the tool to call.
`
	museRecipientUser = `- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: `
)

// truthy is what Python takes for true. Nothing at all isn't.
func (v value) truthy() bool {
	switch v.kind {
	case 't':
		return true
	case '"':
		return v.text != ""
	case '0':
		x, _ := strconv.ParseFloat(v.text, 64)
		return x != 0
	case '{':
		return len(v.keys) > 0
	case '[':
		return len(v.items) > 0
	}
	return false
}

func museQuote(s string) string { return museEsc(value{kind: '"', text: s}.String()) }

// function gives what a tool says of its function, which may be in a field of its own.
func (v value) function() value {
	if f, ok := v.fields["function"]; ok {
		return f
	}
	return v
}

// museTools tells the model what it may call, and lists whom it may write to.
func museTools(all []json.RawMessage) (tools, recipients string, err error) {
	var about, functions strings.Builder
	var names []string
	write := func(name string, f value, deferred bool) {
		description := ""
		if d := f.fields["description"]; d.truthy() {
			if description = d.text; d.kind != '"' {
				description = d.String()
			}
		}
		functions.WriteString("\n{\"name\": " + museQuote(name) + `, "description": `)
		if deferred {
			functions.WriteString(museQuote(description+" [deferred: use tool_search to load full schema]") + `, "defer_loading": true}`)
			return
		}
		parameters := `{"type": "object", "properties": {}, "additionalProperties": false}`
		if p := f.fields["parameters"]; p.truthy() {
			parameters = p.String()
			if _, ok := p.fields["additionalProperties"]; p.kind == '{' && !ok {
				parameters = parameters[:len(parameters)-1] + `, "additionalProperties": false}`
			}
		}
		functions.WriteString(museQuote(description) + `, "parameters": ` + museEsc(parameters) + "}")
	}
	loose := false
	for i, raw := range all {
		v, err := parseValue(raw)
		if err != nil || v.kind != '{' {
			return "", "", fmt.Errorf("tool %d isn't a JSON object", i)
		}
		named := v
		if v.fields["type"].text != "namespace" {
			named = v.function()
		}
		name := named.fields["name"].text
		if name == "" {
			return "", "", fmt.Errorf("tool %d has no name", i)
		}
		if v.fields["type"].text != "namespace" {
			if !loose {
				about.WriteString("\n{\"name\": \"\", \"description\": \"\"}")
				names = append(names, "[func_name] (e.g., "+name+")")
			}
			loose = true
			write(name, named, named.fields["defer_loading"].truthy())
			continue
		}
		// A deferred namespace names its functions only if some of them say that they are not deferred, and then those.
		names = append(names, name+".*")
		deferred, some, none := v.fields["defer_loading"].truthy(), false, false
		for _, m := range v.fields["tools"].items {
			no := m.function().fields["defer_loading"].kind == 'f'
			some, none = some || !no, none || no
		}
		description := v.fields["description"].text
		if deferred {
			if description != "" {
				description += " "
			}
			description += "[deferred: use tool_search to discover functions]"
		}
		about.WriteString("\n{\"name\": " + museQuote(name) + `, "description": ` + museQuote(description))
		if deferred {
			about.WriteString(`, "has_deferred_functions": true`)
		}
		about.WriteString("}")
		for _, m := range v.fields["tools"].items {
			f := m.function()
			if eager := some && none && f.fields["defer_loading"].kind == 'f'; !deferred || eager {
				write(name+"."+f.fields["name"].text, f, !deferred && f.fields["defer_loading"].truthy())
			}
		}
	}
	recipients = museRecipients
	to := []string{`"self"`, `"commentary"`}
	if len(all) > 0 {
		tools = museToolsHead + about.String() + "\n// Function schemas" + functions.String() + museToolsTail
		recipients += museRecipientTool
		slices.Sort(names)
		for _, name := range slices.Compact(names) {
			to = append(to, `"`+museHead(name)+`"`)
		}
	}
	return tools, recipients + museRecipientUser + strings.Join(append(to, `"user"`), ", ") + ".", nil
}

// museNames gives the names that heads may have for tools that museTools took.
func museNames(tools []json.RawMessage) (names []string) {
	for _, raw := range tools {
		v, err := parseValue(raw)
		if err != nil {
			continue
		}
		if v.fields["type"].text == "namespace" {
			names = append(names, museHead(v.fields["name"].text)+".*")
		} else {
			names = append(names, museHead(v.function().fields["name"].text))
		}
	}
	return names
}

var (
	atemPattern      = regexp.MustCompile(`(?s)^\s*<atem:function_calls>\s*<atem:invoke name="([^"]*)">(.*)</atem:invoke>\s*</atem:function_calls>\s*$`)
	atemParamPattern = regexp.MustCompile(`(?s)<atem:parameter name="([^"]*)">(.*?)</atem:parameter>`)
)

// parseAtem reads the body of a message to a tool, or gives nil if it isn't a call.
func parseAtem(body string, tools []json.RawMessage) *toolCall {
	m := atemPattern.FindStringSubmatch(strings.ToValidUTF8(body, "\ufffd"))
	if m == nil || strings.TrimSpace(m[1]) == "" {
		return nil
	}
	var names, texts []string
	for _, p := range atemParamPattern.FindAllStringSubmatch(m[2], -1) {
		names, texts = append(names, html.UnescapeString(p[1])), append(texts, p[2])
	}
	return newCall(html.UnescapeString(m[1]), names, texts, tools)
}
