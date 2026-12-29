#pragma once
// What the tools print: one JSON object per line on stdout.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

inline std::string EscapeJson(const std::string& text)
{
	std::string out;
	for (unsigned char c : text)
	{
		if (c == '"' || c == '\\')
			out += '\\';
		if (c < 0x20)
		{
			char code[8];
			snprintf(code, sizeof(code), "\\u%04x", c);
			out += code;
		}
		else
			out += (char)c;
	}
	return out;
}

// JSON has no infinity and no NaN.
inline std::string WriteReal(double value, int digits = 9)
{
	if (!std::isfinite(value))
		return "null";
	char text[40];
	snprintf(text, sizeof(text), "%.*g", digits, value);
	return text;
}

inline std::string WriteReals(const double* values, size_t count, int digits)
{
	std::string out = "[";
	for (size_t i = 0; i < count; i++)
		out += (i ? "," : "") + WriteReal(values[i], digits);
	return out + "]";
}

inline void PrintLine(const std::string& line)
{
	printf("%s\n", line.c_str());
	fflush(stdout);
}

inline int PrintError(const std::string& error)
{
	PrintLine("{\"event\":\"error\",\"error\":\"" + EscapeJson(error) + "\"}");
	return 1;
}

inline bool ReadTokens(const std::string& path, std::vector<int32_t>& tokens, std::string& error)
{
	std::ifstream file(path);
	for (int32_t token; file >> token;)
		tokens.push_back(token);
	if (!file.eof() || tokens.empty())
	{
		error = "cannot read token ids from " + path;
		return false;
	}
	return true;
}
