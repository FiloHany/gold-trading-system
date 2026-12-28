import time
import asyncio
import re
from telethon.sync import TelegramClient

class TelegramForwarder:
    def __init__(self, api_id, api_hash, phone_number):
        self.api_id = api_id
        self.api_hash = api_hash
        self.phone_number = phone_number
        self.client = TelegramClient('session_' + phone_number, api_id, api_hash)

    async def list_chats(self):
        await self.client.connect()

        if not await self.client.is_user_authorized():
            await self.client.send_code_request(self.phone_number)
            await self.client.sign_in(self.phone_number, input('Enter the code: '))

        dialogs = await self.client.get_dialogs()
        with open(f"chats_of_{self.phone_number}.txt", "w", encoding="utf-8") as chats_file:
            for dialog in dialogs:
                print(f"Chat ID: {dialog.id}, Title: {dialog.title}")
                chats_file.write(f"Chat ID: {dialog.id}, Title: {dialog.title}\n")
        print("List of groups printed successfully!")

    async def forward_messages_to_channel(self, source_chat_id, destination_channel_id):
        await self.client.connect()

        if not await self.client.is_user_authorized():
            await self.client.send_code_request(self.phone_number)
            await self.client.sign_in(self.phone_number, input('Enter the code: '))

        last_message_id = (await self.client.get_messages(source_chat_id, limit=1))[0].id

        while True:
            print("Checking for messages and forwarding them...")
            messages = await self.client.get_messages(source_chat_id, min_id=last_message_id, limit=None)

            for message in reversed(messages):
                parsed_message = self.parse_message(message.text)
                if parsed_message:
                    formatted_message = self.format_message(parsed_message)
                    print(f"Forwarding: {formatted_message}")
                    await self.client.send_message(destination_channel_id, formatted_message)
                else:
                    print(f"Failed to parse message: {message.text}")

                last_message_id = max(last_message_id, message.id)

            await asyncio.sleep(5)

    def parse_message(self, message_text):
        """
        Parse a message in any format to extract trade details.
        Returns a dictionary with defaults for missing values.
        """
        try:
            # Extract action (buy/sell)
            action_match = re.search(r"\b(buy|sell)\b", message_text, re.IGNORECASE)
            action = action_match.group(0).capitalize() if action_match else None

            # Extract symbol
            symbol_match = re.search(r"\b(?:gold|silver|eurusd|usdjpy|gbpusd|audusd|.+?)\b", message_text, re.IGNORECASE)
            symbol = symbol_match.group(0).upper() if symbol_match else None

            # Extract volume, TP, and SL
            vol_match = re.search(r"Vol(?:ume)?\s*[:\-]\s*(\d+\.?\d*)", message_text, re.IGNORECASE)
            tp_match = re.search(r"TP\s*[:\-]\s*(\d+)", message_text, re.IGNORECASE)
            sp_match = re.search(r"SP\s*[:\-]\s*(\d+)", message_text, re.IGNORECASE)

            return {
            "action": action,  # Keep capitalized for clarity
            "symbol": symbol,  # Uppercase for standardization
            "volume": float(vol_match.group(1)) if vol_match else 0.01,
            "tp": float(tp_match.group(1)) if tp_match else 0.0,
            "sl": float(sp_match.group(1)) if sp_match else 0.0,
            }
        except Exception as e:
            print(f"Error parsing message: {e}")
            return None


    def format_message(self, parsed_data):
        """
        Format the parsed data into the required standardized format.
        """
        return (
        f"{parsed_data['symbol']},"
        f"{parsed_data['volume']},"
        f"{parsed_data['tp']},"
        f"{parsed_data['sl']},"
        f"{parsed_data['action']}"  # Use the original action capitalization
        )


# Function to read credentials from file
def read_credentials():
    try:
        with open("credentials.txt", "r") as file:
            lines = file.readlines()
            api_id = lines[0].strip()
            api_hash = lines[1].strip()
            phone_number = lines[2].strip()
            return api_id, api_hash, phone_number
    except FileNotFoundError:
        print("Credentials file not found.")
        return None, None, None

# Function to write credentials to file
def write_credentials(api_id, api_hash, phone_number):
    with open("credentials.txt", "w") as file:
        file.write(api_id + "\n")
        file.write(api_hash + "\n")
        file.write(phone_number + "\n")

async def main():
    api_id, api_hash, phone_number = read_credentials()
    if api_id is None or api_hash is None or phone_number is None:
        api_id = input("Enter your API ID: ")
        api_hash = input("Enter your API Hash: ")
        phone_number = input("Enter your phone number: ")
        write_credentials(api_id, api_hash, phone_number)

    forwarder = TelegramForwarder(api_id, api_hash, phone_number)

    print("Choose an option:")
    print("1. List Chats")
    print("2. Forward Messages")

    choice = input("Enter your choice: ")

    if choice == "1":
        await forwarder.list_chats()
    elif choice == "2":
        source_chat_id = int(input("Enter the source chat ID: "))
        destination_channel_id = int(input("Enter the destination chat ID: "))
        await forwarder.forward_messages_to_channel(source_chat_id, destination_channel_id)
    else:
        print("Invalid choice")

if __name__ == "__main__":
    asyncio.run(main())
