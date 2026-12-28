from PIL import Image, ImageDraw

def create_icon():
    # Create a new image with a gold background
    size = (256, 256)
    image = Image.new('RGB', size, (218, 165, 32))  # Gold color
    draw = ImageDraw.Draw(image)
    
    # Draw a simple trading chart symbol
    points = [
        (50, 200),  # Start
        (100, 100),  # Up
        (150, 180),  # Down
        (200, 50)   # Final up
    ]
    draw.line(points, fill=(255, 255, 255), width=10)  # White line
    
    # Save as ICO
    image.save('icon.ico', format='ICO', sizes=[(256, 256)])

if __name__ == "__main__":
    create_icon() 