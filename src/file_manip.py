from pathlib import Path

class FileManip():
    def __init__(self):
        self.retrieved_text : str = ""
    
    @staticmethod
    def read_file(path : str | Path | None) -> str:
        with open(path, "r", encoding = "utf-8") as file: 
            raw_text = file.read()

        FileManip.retrieved_text = raw_text
        return raw_text
    
    def print_text_in_mem(self):
        print("="*50)
        print("\n")
        print(self.retrieved_text)
        print("\n")
