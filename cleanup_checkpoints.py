"""
Utility script to clean up old checkpoint files
"""

import os
import argparse
import glob


def main():
    parser = argparse.ArgumentParser(description='Clean up checkpoint files')
    parser.add_argument('--dir', type=str, default='checkpoints', 
                       help='Checkpoint directory (default: checkpoints)')
    parser.add_argument('--keep-latest', type=int, default=5,
                       help='Keep the N latest checkpoints (default: 5)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Show what would be deleted without actually deleting')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.dir):
        print(f"Directory {args.dir} does not exist.")
        return
    
    # Find all checkpoint files
    pattern = os.path.join(args.dir, 'agent_checkpoint_*.pkl')
    checkpoints = glob.glob(pattern)
    
    if not checkpoints:
        print(f"No checkpoint files found in {args.dir}")
        return
    
    # Sort by modification time (newest first)
    checkpoints.sort(key=os.path.getmtime, reverse=True)
    
    # Files to delete (all except the N latest)
    to_delete = checkpoints[args.keep_latest:]
    
    if not to_delete:
        print(f"Found {len(checkpoints)} checkpoint(s). All will be kept.")
        return
    
    print(f"Found {len(checkpoints)} checkpoint(s).")
    print(f"Keeping {min(args.keep_latest, len(checkpoints))} latest.")
    print(f"Will delete {len(to_delete)} checkpoint(s):")
    
    for f in to_delete:
        size = os.path.getsize(f) / 1024  # Size in KB
        print(f"  - {f} ({size:.1f} KB)")
    
    if args.dry_run:
        print("\n[DRY RUN] No files were deleted.")
        return
    
    # Confirm deletion
    response = input(f"\nDelete these {len(to_delete)} file(s)? (y/N): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    # Delete files
    deleted = 0
    for f in to_delete:
        try:
            os.remove(f)
            deleted += 1
        except Exception as e:
            print(f"Error deleting {f}: {e}")
    
    print(f"\nDeleted {deleted} checkpoint file(s).")


if __name__ == '__main__':
    main()

